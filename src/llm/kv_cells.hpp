#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace litenpu::llm {

// Keeps track of which cells of the KV cache hold the tokens of which sequence. A cell can belong to several sequences
// that share a part of their text, and then has the same position in all of them. This class only does the accounting;
// the keys and values are somewhere else.
//
// Ranges of positions are half open. Methods that can throw std::bad_alloc change nothing then.
class KvCells {
 public:
  // The tokens of a sequence by their positions, which rise but can have gaps.
  struct Sequence {
    std::vector<int32_t> tokens;
    std::vector<int32_t> positions;
    std::vector<uint32_t> cells;

    size_t Size() const noexcept { return tokens.size(); }
    // The position for the next token.
    int32_t End() const noexcept { return positions.empty() ? 0 : positions.back() + 1; }
    // How many tokens are before a position.
    size_t CountBefore(int64_t position) const noexcept;
  };

  // Cells that follow each other.
  struct Run {
    uint32_t first;
    uint32_t count;
  };

  // A part of a shift: these keys turn by the distance, and move if from and to differ.
  struct Move {
    uint32_t from;
    uint32_t to;
    uint32_t count;
  };

  KvCells(size_t n_cells, size_t n_sequences);

  size_t SequenceCount() const noexcept { return sequences_.size(); }
  const Sequence& Get(size_t seq) const noexcept { return sequences_[seq]; }
  size_t FreeCount() const noexcept { return free_; }
  // How many of the first n cells of the sequence, starting at index first, belong only to it.
  size_t CountOwn(size_t seq, size_t first, size_t n) const noexcept;

  // Adds a token behind all others of its sequence. There must be a free cell.
  void Append(size_t seq, int32_t token, int32_t position);
  // Keeps the first n tokens.
  void Truncate(size_t seq, size_t n) noexcept;

  void Clear() noexcept;
  void Remove(size_t seq, int64_t begin, int64_t end) noexcept;
  void Keep(size_t seq) noexcept;
  // Lets another sequence share a range. It takes the place of what the other one has in this range.
  void Copy(size_t from, size_t to, int64_t begin, int64_t end);

  enum class ShiftResult { Ok, BadPosition, NoFreeCell };
  // Moves the tokens in a range to other positions. They must not become negative, or pass other tokens. Cells that
  // others use too are replaced by new ones. Unless the result is Ok, nothing changes.
  ShiftResult Shift(size_t seq, int64_t begin, int64_t end, int64_t distance, std::vector<Move>& out_moves);

  // Appends the runs that hold n tokens of a sequence, in order.
  void AppendRuns(size_t seq, size_t n, std::vector<Run>& out, size_t first = 0) const;

  // A range of positions.
  struct Range {
    int64_t begin = 0;
    int64_t end = 0;
  };
  // Removes the oldest tokens until n cells are free. Each sequence keeps its last n_last positions, and those in its
  // range of keep. False if that is not enough.
  bool MakeRoom(size_t n, int64_t n_last, const std::vector<Range>& keep) noexcept;

 private:
  uint32_t FindFree(const Sequence& after) const noexcept;
  void Release(uint32_t cell) noexcept;
  void Erase(Sequence& s, size_t first, size_t last) noexcept;

  std::vector<uint32_t> uses_;  // how many sequences a cell belongs to
  std::vector<Sequence> sequences_;
  size_t free_;
};

}  // namespace litenpu::llm
