#include "llm/kv_cells.hpp"

#include <algorithm>
#include <limits>

namespace litenpu::llm {

size_t KvCells::Sequence::CountBefore(int64_t position) const noexcept {
  return static_cast<size_t>(
      std::partition_point(positions.begin(), positions.end(), [&](int32_t p) { return p < position; }) -
      positions.begin());
}

KvCells::KvCells(size_t n_cells, size_t n_sequences) : uses_(n_cells), sequences_(n_sequences), free_(n_cells) {}

size_t KvCells::CountOwn(size_t seq, size_t first, size_t n) const noexcept {
  const Sequence& s = sequences_[seq];
  return static_cast<size_t>(std::count_if(s.cells.begin() + static_cast<std::ptrdiff_t>(first),
                                           s.cells.begin() + static_cast<std::ptrdiff_t>(first + n),
                                           [&](uint32_t cell) { return uses_[cell] == 1u; }));
}

// Long runs are the fastest to read. So a sequence goes on behind its last cell if it can. If not, it starts in the
// largest gap, with room before it for the sequence whose cells end there.
uint32_t KvCells::FindFree(const Sequence& after) const noexcept {
  if (!after.cells.empty()) {
    const size_t next = size_t{after.cells.back()} + 1u;
    if (next < uses_.size() && uses_[next] == 0u) return static_cast<uint32_t>(next);
  }
  size_t best = 0;
  size_t best_size = 0;
  for (size_t i = 0; i < uses_.size();) {
    if (uses_[i] != 0u) {
      ++i;
      continue;
    }
    const size_t begin = i;
    while (i < uses_.size() && uses_[i] == 0u) ++i;
    if (i - begin > best_size) {
      best = begin;
      best_size = i - begin;
    }
  }
  for (const Sequence& s : sequences_) {
    if (!s.cells.empty() && size_t{s.cells.back()} + 1u == best) {
      return static_cast<uint32_t>(best + best_size / 2u);
    }
  }
  return static_cast<uint32_t>(best);
}

void KvCells::Append(size_t seq, int32_t token, int32_t position) {
  Sequence& s = sequences_[seq];
  const size_t size = s.Size() + 1u;
  if (s.cells.capacity() < size || s.positions.capacity() < size || s.tokens.capacity() < size) {
    const size_t capacity = std::max<size_t>(2u * size, 64u);
    s.tokens.reserve(capacity);
    s.positions.reserve(capacity);
    s.cells.reserve(capacity);
  }
  const uint32_t cell = FindFree(s);
  ++uses_[cell];
  --free_;
  s.tokens.push_back(token);
  s.positions.push_back(position);
  s.cells.push_back(cell);
}

void KvCells::Release(uint32_t cell) noexcept {
  if (--uses_[cell] == 0u) ++free_;
}

void KvCells::Erase(Sequence& s, size_t first, size_t last) noexcept {
  for (size_t i = first; i < last; ++i) Release(s.cells[i]);
  const auto erase = [&](auto& list) {
    list.erase(list.begin() + static_cast<std::ptrdiff_t>(first), list.begin() + static_cast<std::ptrdiff_t>(last));
  };
  erase(s.tokens);
  erase(s.positions);
  erase(s.cells);
}

void KvCells::Truncate(size_t seq, size_t n) noexcept {
  Sequence& s = sequences_[seq];
  Erase(s, std::min(n, s.Size()), s.Size());
}

void KvCells::Clear() noexcept {
  for (size_t seq = 0; seq < sequences_.size(); ++seq) Truncate(seq, 0);
}

void KvCells::Remove(size_t seq, int64_t begin, int64_t end) noexcept {
  Sequence& s = sequences_[seq];
  const size_t first = s.CountBefore(begin);
  Erase(s, first, std::max(first, s.CountBefore(end)));
}

void KvCells::Keep(size_t seq) noexcept {
  for (size_t other = 0; other < sequences_.size(); ++other) {
    if (other != seq) Truncate(other, 0);
  }
}

void KvCells::Copy(size_t from, size_t to, int64_t begin, int64_t end) {
  if (from == to || begin >= end) return;
  const Sequence& source = sequences_[from];
  const size_t first = source.CountBefore(begin);
  const size_t last = source.CountBefore(end);
  Sequence& old = sequences_[to];
  const size_t before = old.CountBefore(begin);
  const size_t after = old.CountBefore(end);

  Sequence result;
  const auto join = [&](const auto& old_list, const auto& new_list, auto& out) {
    out.reserve(before + (last - first) + (old_list.size() - after));
    const auto at = [](const auto& list, size_t i) { return list.begin() + static_cast<std::ptrdiff_t>(i); };
    out.insert(out.end(), old_list.begin(), at(old_list, before));
    out.insert(out.end(), at(new_list, first), at(new_list, last));
    out.insert(out.end(), at(old_list, after), old_list.end());
  };
  join(old.tokens, source.tokens, result.tokens);
  join(old.positions, source.positions, result.positions);
  join(old.cells, source.cells, result.cells);

  for (size_t i = first; i < last; ++i) ++uses_[source.cells[i]];  // first, because they may share some already
  for (size_t i = before; i < after; ++i) Release(old.cells[i]);
  old = std::move(result);
}

KvCells::ShiftResult KvCells::Shift(
    size_t seq, int64_t begin, int64_t end, int64_t distance, std::vector<Move>& out_moves) {
  out_moves.clear();
  Sequence& s = sequences_[seq];
  const size_t first = s.CountBefore(begin);
  const size_t last = std::max(first, s.CountBefore(end));
  if (first == last || distance == 0) return ShiftResult::Ok;
  const int64_t lowest = first > 0u ? int64_t{s.positions[first - 1u]} + 1 : 0;
  // The next token still needs a position.
  const int64_t highest = last < s.Size() ? int64_t{s.positions[last]} - 1 : std::numeric_limits<int32_t>::max() - 1;
  // Written so that nothing overflows.
  if (distance < lowest - s.positions[first] || distance > highest - s.positions[last - 1u]) {
    return ShiftResult::BadPosition;
  }
  const size_t n = last - first;
  if (n - CountOwn(seq, first, n) > free_) return ShiftResult::NoFreeCell;

  // A Move is never larger than one cell, so this is enough for all.
  out_moves.reserve(n);
  Sequence placed;  // where FindFree goes on
  placed.cells.reserve(1);
  for (size_t i = first; i < last; ++i) {
    const uint32_t from = s.cells[i];
    uint32_t to = from;
    if (uses_[from] > 1u) {
      to = FindFree(placed);
      placed.cells.assign(1, to);
      ++uses_[to];
      --free_;
      --uses_[from];
      s.cells[i] = to;
    }
    s.positions[i] = static_cast<int32_t>(s.positions[i] + distance);
    if (!out_moves.empty() && out_moves.back().from + out_moves.back().count == from &&
        out_moves.back().to + out_moves.back().count == to) {
      ++out_moves.back().count;
    } else {
      out_moves.push_back({from, to, 1u});
    }
  }
  return ShiftResult::Ok;
}

bool KvCells::MakeRoom(size_t n, int64_t n_last, const std::vector<Range>& keep) noexcept {
  while (free_ < n) {
    // From the sequence with the most tokens to spare, so that all can go back about as far.
    size_t best = 0, best_first = 0, best_count = 0, best_total = 0;
    for (size_t seq = 0; seq < sequences_.size(); ++seq) {
      const Sequence& s = sequences_[seq];
      const size_t last = s.CountBefore(int64_t{s.End()} - n_last);
      const size_t kept = std::min(last, s.CountBefore(keep[seq].begin));
      const size_t after = std::clamp(s.CountBefore(keep[seq].end), kept, last);
      const size_t total = kept + (last - after);
      if (total <= best_total) continue;
      best = seq;
      best_total = total;
      best_first = kept > 0u ? 0u : after;
      best_count = kept > 0u ? kept : last - after;
    }
    if (best_total == 0u) return false;
    const size_t count = std::min(best_count, n - free_);  // cells that others use too do not become free
    Erase(sequences_[best], best_first, best_first + count);
  }
  return true;
}

void KvCells::AppendRuns(size_t seq, size_t n, std::vector<Run>& out, size_t first) const {
  const Sequence& s = sequences_[seq];
  const size_t begin = out.size();
  for (size_t i = first; i < first + n; ++i) {
    if (out.size() > begin && out.back().first + out.back().count == s.cells[i]) {
      ++out.back().count;
    } else {
      out.push_back({s.cells[i], 1u});
    }
  }
}

}  // namespace litenpu::llm
