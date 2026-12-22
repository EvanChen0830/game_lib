# game_lib

一個環境介面，同時給 CFR 和 multi-agent RL 用。任何多人賽局都可以；規則可以用 PyTorch 或 C++ 寫，訓練、評估、畫圖都在 Python。

```bash
uv sync
uv run python examples/kuhn_cfr.py       # 精確解 Kuhn poker，含一個用 lambda 寫的 CFR 變體
uv run python examples/fishery.py        # CFR 和 PPO 在公共漁場一起學，換一行效用，輸出網頁
uv run python examples/league.py         # 對手聯盟、學習順序、評估、checkpoint
uv run pytest
```

## 為什麼 CFR 和 RL 可以共用

- **狀態是資料，不是物件。** `simulator.step(state, action)` 回傳新狀態，模擬器本身不記任何一局。CFR 要「回到同一個決策，把每個動作都試一次」，就是 `state[rows]`；RL 則一直往下走。
- **亂數跟著局走。** 每個亂數只由 `(seed, clock, 用途, 位置)` 決定，所以同一決策的各個分支遇到同樣的運氣，差異只來自動作。C++ 產生的數字和 Python 相同。
- **學習規則只有兩步：** `collect`（玩並測量）和 `update`（學）。CFR 與 PPO 只差在這兩步裡面，所以能在同一場賽局裡同時學。

## 結構

| 資料夾 | 內容 | 要改時繼承 |
|---|---|---|
| `core/` | 所有介面、`State`、`Discrete`/`Box`、`Arena`（讓 agent 玩） | |
| `simulator/` | `KuhnPoker` `LeducPoker` `OneShotGame` `Pursuit` `Fishery` `NativeSimulator`（C++） | `BaseSimulator`、`BaseTreeSimulator` |
| `model/` | `MLP` `EventPoolModel` | `BaseModel` |
| `agent/` | `RuleAgent` `UniformAgent` `NetworkAgent` `TabularAgent` `MixtureAgent` `ExploringAgent` | `BaseAgent` |
| `cfr/` | `TabularCFR` `CFRPlus` `LinearCFR` `DiscountedCFR` `PredictiveCFRPlus` `DeepCFR` `OnlineMirrorDescent`；`GameTree`；`ExternalSampling` `Rollout` | `BaseMethod`、`BaseEstimator` |
| `marl/` | `PPO` `MAPPO` | `BaseMethod` |
| `trainer/` | `Trainer` `Role` `Frozen` `LeagueTrainer` | `BaseTrainer` |
| `storage/` | `AppendStorage` `RingStorage` `ReservoirStorage`；`RunFolder`（設定、log、checkpoint） | `BaseStorage` |
| `evaluator/` | `PayoffEvaluator` `NashConvEvaluator` `BestResponseEvaluator` | `BaseEvaluator` |
| `render/` | `record` `TextRenderer` `HtmlRenderer` | `BaseRenderer` |

張量的形狀到處一樣：`N` 局、`P` 個座位。觀察 `[N, P, D]`、動作 `[N, P, dims]`、報酬 `[N, P]`。

## 寫一個賽局

四個方法：發牌、走一步、看到什麼、結束沒。

```python
import torch
from game_lib.core import BaseSimulator, Discrete, State


class Nim(BaseSimulator):
    """兩人輪流拿 1 到 3 根，拿到最後一根的贏。"""

    num_players = 2
    action_space = Discrete(3)
    observation_size = 1

    def initial(self, draw):
        sticks = 5 + (draw(1)[:, 0] * 10).long()          # draw(k) 是 [N, k] 個 0 到 1 的亂數
        return State(sticks=sticks, turn=torch.zeros_like(sticks))

    def transition(self, state, action, draw):
        taken = action[..., 0].gather(1, state.turn[:, None])[:, 0] + 1
        sticks = state.sticks - taken
        won = (sticks == 0).float()
        sign = 1.0 - 2.0 * state.turn
        reward = torch.stack([won * sign, -won * sign], -1)
        return state.replace(sticks=sticks, turn=1 - state.turn), reward

    def observe(self, state):
        return state.sticks[:, None, None].expand(-1, 2, 1).float()

    def done(self, state):
        return state.sticks == 0

    # 以下兩個不需要就不用寫
    def active(self, state):                              # 輪到誰；預設所有人同時
        return state.turn[:, None] == torch.arange(2, device=state.device)

    def legal(self, state):                               # 哪些選項可用；預設全部
        options = torch.arange(1, 4, device=state.device)
        return (options <= state.sticks[:, None])[:, None].expand(-1, 2, -1)
```

- 一次報酬的賽局一行就好：`OneShotGame(2, Discrete(3), lambda action: ...)`。
- 同時做多個選擇（例如移動和發訊號）：`Discrete(move=5, signal=3)`，每個各自學。連續動作：`Box(low, high)`（只給 RL）。
- 運氣能列舉的小賽局改繼承 `BaseTreeSimulator`，就能用 `GameTree` 求精確解和 NashConv。

## 讓不同的人用不同方法學

```python
from game_lib.cfr import DeepCFR, Rollout
from game_lib.marl import PPO
from game_lib.model import MLP
from game_lib.trainer import Role, Trainer

game = Nim()
cfr = DeepCFR(game.action_space, lambda: MLP(1, 3, 64), Rollout(share=0.5), games=256, steps=100)
ppo = PPO(game.action_space, lambda: MLP(1, 3, 64), lambda: MLP(1, 1, 64), games=256)

trainer = Trainer(
    game,
    [
        Role("cfr", [0], cfr),
        Role("ppo", [1], ppo, utility=lambda reward, before, after: 2 * reward),
    ],
    schedule=lambda t: ["cfr", "ppo"] if t % 2 else ["ppo"],
)
trainer.fit(4)
agents = trainer.agents()   # CFR 給平均策略，PPO 給最新策略
```

效用屬於 `Role`，不屬於賽局：`(reward, before, after) -> [N, P]`，`before` 和 `after` 是走這一步前後的狀態。

## 用 lambda 還是用繼承

小規則傳 lambda，要改行為就繼承。`Trainer` 的 `schedule` 和 `opponent` 兩種都行。

```python
from game_lib.agent import RuleAgent
from game_lib.cfr import GameTree, TabularCFR
from game_lib.simulator import KuhnPoker

tree = GameTree(KuhnPoker())
mine = TabularCFR(
    tree,
    accumulate=lambda total, new, t: (total + new).clamp(min=0),  # 遺憾怎麼累加
    weight=lambda t: t**2,                                        # 平均策略裡每輪的權重
)
always_first = RuleAgent(lambda observation, legal: torch.eye(3)[torch.zeros(len(legal)).long()])


class Softmax(DeepCFR):
    """換掉「遺憾 → 策略」那一步，其他照舊。"""

    def head(self, version):
        return lambda outputs, legal: self.space.distribution(outputs * version, legal)


class PunishTheLeader(Trainer):
    """學的時候，對手固定是訓練好的平均策略。"""

    def opponent(self, learner, role):
        return role.method.result()
```

自己的學習方法繼承 `BaseMethod`：`collect`、`update`、`acting`，加上存取狀態的兩個方法。

## 用 C++ 寫規則

寫一個純資料的 struct，最後加 `GAME_LIB_EXPORT(MyGame)`。完整的例子是 `game_lib/native/kuhn.cpp`（約 40 行），要實作哪些函數寫在 `game_lib/native/game.hpp` 開頭。

```python
from game_lib.simulator import NativeSimulator
from game_lib.simulator.native import HEADERS

game = NativeSimulator(HEADERS / "kuhn.cpp")   # 自動編譯；程式沒變就用快取
```

之後和 Python 寫的賽局完全一樣用。C++ 的賽局在原地更新（`in_place = True`），只有還需要舊狀態時才複製。

## 測量、存檔、看一局

```python
from pathlib import Path
from game_lib.evaluator import BestResponseEvaluator, PayoffEvaluator
from game_lib.render import HtmlRenderer, record
from game_lib.storage import RunFolder

Trainer(
    Nim(), [Role("both", [0, 1], cfr)],
    evaluators=[PayoffEvaluator(1000)],
    folder=RunFolder("runs/nim", best="payoff_0"),   # config.json, metrics.jsonl, last.pt, best.pt
    on_round=[lambda t, metrics: print(t, metrics["payoff_0"])],
).fit(6, resume=True)

frames = record(trainer.arena, agents, seed=0)
page = HtmlRenderer(lambda frame: f"<h1>{'|' * int(frame.state.sticks[0])}</h1>").show(frames)
Path("runs/nim.html").write_text(page)
```

賽局太大、算不了 NashConv 時，`BestResponseEvaluator` 會另外訓練一個對手，看能多賺多少；這是下界。

## 目前的限制

- 每一步都會回到 Python。規則寫成 C++ 可以加快規則本身，但局數少、步數多的賽局仍會慢；真的需要時，寫一個 `BaseEstimator`，在 C++ 裡做完整段分支。
- 狀態很大的賽局要把 `Rollout(chunk=...)` 調小，否則所有分支會同時佔用記憶體。
- 一個選擇的合法性不能依賴同一步的另一個選擇。
- `GameTree` 的遺憾和 NashConv 用賽局本身的報酬，不看 `Role` 的效用。
- agent 可以有記憶（`begin`、`memory`），但沒有附循環網路；`PPO` 和 `DeepCFR` 訓練的網路只看當下的觀察。
- C++ 的賽局狀態在 CPU 上；PyTorch 寫的賽局可以整個放 GPU（`Trainer(..., device="cuda")`）。
