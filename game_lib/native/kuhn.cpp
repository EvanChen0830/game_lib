// Kuhn poker in C++: the shortest complete example of a native game, and a check that both languages agree.
#include "game.hpp"

struct Kuhn {
  static constexpr int PLAYERS = 2, OBSERVATION = 11, HEADS = 1, OPTIONS[HEADS] = {2};
  int card[2], history[3], moves;

  void reset(const double*, game_lib::Draw& draw) {
    static const int deals[6][2] = {{0, 1}, {0, 2}, {1, 0}, {1, 2}, {2, 0}, {2, 1}};
    std::memcpy(card, deals[draw.below(6)], sizeof card);
    for (int& move : history) move = -1;
  }
  bool done() { return moves == 3 || (moves == 2 && !(history[0] == 0 && history[1] == 1)); }
  bool active(int player) { return moves % 2 == player; }
  bool legal(int, int) { return true; }
  void step(const int64_t* action, float* reward, game_lib::Draw&) {
    history[moves] = static_cast<int>(action[moves % 2]);
    moves++;
    float gain = 0;
    if (done()) {
      const bool bet = history[0] == 1 || history[1] == 1, answered = history[moves - 1] == 1;
      if (bet && !answered) gain = history[0] == 1 ? 1 : -1;  // the last player passed: the bettor wins the ante
      else gain = (card[0] > card[1] ? 1.f : -1.f) * (bet ? 2 : 1);
    }
    reward[0] = gain;
    reward[1] = -gain;
  }
  void observe(int player, float* out) {
    std::memset(out, 0, OBSERVATION * sizeof(float));
    out[player] = 1;
    out[2 + card[player]] = 1;
    for (int move = 0; move < moves; move++) out[5 + 2 * move + history[move]] = 1;
  }
};
GAME_LIB_EXPORT(Kuhn)
