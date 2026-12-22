// Write a game in C++ and play it from Python (game_lib/simulator/native.py).
//
// A game is a plain struct. It must be trivially copyable - fixed-size arrays, no std::vector, no pointer to
// itself - because Python copies games byte by byte to try several actions on the same position.
//
//   struct MyGame {
//     static constexpr int PLAYERS = 2, OBSERVATION = 11, HEADS = 1, OPTIONS[HEADS] = {2};
//     void reset(const double* settings, game_lib::Draw& draw);                 // memory is zeroed before
//     void step(const int64_t* action, float* reward, game_lib::Draw& draw);    // action[PLAYERS*HEADS], reward[PLAYERS]
//     bool done();
//     bool active(int player);                                                  // does this seat decide now?
//     bool legal(int player, int option);                                       // option: position among all heads' options
//     void observe(int player, float* out);                                     // out[OBSERVATION]
//   };
//   GAME_LIB_EXPORT(MyGame)
#pragma once
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>

namespace game_lib {

inline uint64_t mix(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull;
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}

// The random numbers of one step: draw() is uniform in [0, 1). Same numbers as Draw in core/random.py.
struct Draw {
  uint64_t key, used;
  double operator()() { return (mix(key + used++ * 0x9E3779B97F4A7C15ull) >> 40) * 0x1p-24; }
  int below(int count) { return static_cast<int>((*this)() * count); }
};

template <class Game> constexpr int options() {
  int total = 0;
  for (int head = 0; head < Game::HEADS; head++) total += Game::OPTIONS[head];
  return total;
}

// Calls work(game, i) for every game of a batch, on all processor cores.
template <class Game, class Work> void each(int64_t n, char* state, Work work) {
#pragma omp parallel for schedule(dynamic, 16)
  for (int64_t i = 0; i < n; i++) work(*reinterpret_cast<Game*>(state + i * sizeof(Game)), i);
}

template <class Game> void shape(int64_t* out) {
  out[0] = sizeof(Game), out[1] = Game::PLAYERS, out[2] = Game::OBSERVATION, out[3] = Game::HEADS;
  for (int head = 0; head < Game::HEADS; head++) out[4 + head] = Game::OPTIONS[head];
}

template <class Game> void reset(int64_t n, char* state, const uint64_t* key, const double* settings) {
  each<Game>(n, state, [=](Game& game, int64_t i) {
    std::memset(static_cast<void*>(&game), 0, sizeof(Game));
    Draw draw{key[i], 0};
    game.reset(settings, draw);
  });
}

template <class Game> void step(int64_t n, char* state, const uint64_t* key, const int64_t* action, float* reward) {
  each<Game>(n, state, [=](Game& game, int64_t i) {
    Draw draw{key[i], 0};
    game.step(action + i * Game::PLAYERS * Game::HEADS, reward + i * Game::PLAYERS, draw);
  });
}

template <class Game> void done(int64_t n, char* state, uint8_t* out) {
  each<Game>(n, state, [=](Game& game, int64_t i) { out[i] = game.done(); });
}

template <class Game> void active(int64_t n, char* state, uint8_t* out) {
  each<Game>(n, state, [=](Game& game, int64_t i) {
    for (int p = 0; p < Game::PLAYERS; p++) out[i * Game::PLAYERS + p] = game.active(p);
  });
}

template <class Game> void legal(int64_t n, char* state, uint8_t* out) {
  constexpr int count = options<Game>();
  each<Game>(n, state, [=](Game& game, int64_t i) {
    for (int p = 0; p < Game::PLAYERS; p++)
      for (int a = 0; a < count; a++) out[(i * Game::PLAYERS + p) * count + a] = game.legal(p, a);
  });
}

template <class Game> void observe(int64_t n, char* state, float* out) {
  each<Game>(n, state, [=](Game& game, int64_t i) {
    for (int p = 0; p < Game::PLAYERS; p++) game.observe(p, out + (i * Game::PLAYERS + p) * Game::OBSERVATION);
  });
}

}  // namespace game_lib

// The functions Python calls.
#define GAME_LIB_EXPORT(GAME)                                                                                \
  static_assert(std::is_trivially_copyable<GAME>::value, "a game must be plain data");                       \
  extern "C" {                                                                                               \
  void game_shape(int64_t* out) { game_lib::shape<GAME>(out); }                                              \
  void game_reset(int64_t n, char* s, const uint64_t* k, const double* in) { game_lib::reset<GAME>(n, s, k, in); } \
  void game_step(int64_t n, char* s, const uint64_t* k, const int64_t* a, float* r) { game_lib::step<GAME>(n, s, k, a, r); } \
  void game_done(int64_t n, char* s, uint8_t* out) { game_lib::done<GAME>(n, s, out); }                      \
  void game_active(int64_t n, char* s, uint8_t* out) { game_lib::active<GAME>(n, s, out); }                  \
  void game_legal(int64_t n, char* s, uint8_t* out) { game_lib::legal<GAME>(n, s, out); }                    \
  void game_observe(int64_t n, char* s, float* out) { game_lib::observe<GAME>(n, s, out); }                  \
  }
