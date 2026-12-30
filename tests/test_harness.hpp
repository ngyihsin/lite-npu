#pragma once

#include <cmath>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

namespace litenpu_test {

struct TestCase {
  std::string name;
  std::function<void()> fn;
};

inline std::vector<TestCase>& Registry() {
  static std::vector<TestCase> tests;
  return tests;
}

inline int& FailureCount() {
  static int failures = 0;
  return failures;
}

struct Registrar {
  Registrar(const char* name, std::function<void()> fn) {
    Registry().push_back(TestCase{name, std::move(fn)});
  }
};

inline int RunAll(const char* suite_name) {
  int passed = 0;
  int failed = 0;
  for (const auto& tc : Registry()) {
    const int before = FailureCount();
    std::fprintf(stderr, "[RUN] %s::%s\n", suite_name, tc.name.c_str());  // shows where a crash was
    tc.fn();
    if (FailureCount() == before) {
      ++passed;
    } else {
      ++failed;
      std::fprintf(stderr, "[FAIL] %s::%s\n", suite_name, tc.name.c_str());
    }
  }
  std::printf("[%s] %d passed, %d failed\n", suite_name, passed, failed);
  return failed == 0 ? 0 : 1;
}

}  // namespace litenpu_test

#define TEST_CASE(Name)                                                     \
  static void TestFn_##Name();                                              \
  static ::litenpu_test::Registrar TestReg_##Name(#Name, &TestFn_##Name);   \
  static void TestFn_##Name()

#define EXPECT_TRUE(cond)                                                          \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      ++::litenpu_test::FailureCount();                                            \
      std::fprintf(stderr, "  %s:%d: EXPECT_TRUE failed: %s\n", __FILE__, __LINE__,\
                   #cond);                                                         \
    }                                                                              \
  } while (0)

#define EXPECT_FALSE(cond) EXPECT_TRUE(!(cond))

#define EXPECT_EQ(a, b)                                                            \
  do {                                                                             \
    if (!((a) == (b))) {                                                           \
      ++::litenpu_test::FailureCount();                                            \
      std::fprintf(stderr, "  %s:%d: EXPECT_EQ failed: %s == %s\n", __FILE__,      \
                   __LINE__, #a, #b);                                              \
    }                                                                              \
  } while (0)

#define EXPECT_NE(a, b)                                                            \
  do {                                                                             \
    if (!((a) != (b))) {                                                           \
      ++::litenpu_test::FailureCount();                                            \
      std::fprintf(stderr, "  %s:%d: EXPECT_NE failed: %s != %s\n", __FILE__,      \
                   __LINE__, #a, #b);                                              \
    }                                                                              \
  } while (0)

#define EXPECT_NEAR(a, b, tol)                                                     \
  do {                                                                             \
    const double a_val_ = static_cast<double>(a);                                  \
    const double b_val_ = static_cast<double>(b);                                  \
    const double diff_ = std::fabs(a_val_ - b_val_);                               \
    if (!(diff_ <= static_cast<double>(tol))) {                                    \
      ++::litenpu_test::FailureCount();                                            \
      std::fprintf(stderr,                                                         \
                   "  %s:%d: EXPECT_NEAR failed: |%g - %g| = %g > %g\n",           \
                   __FILE__, __LINE__, a_val_, b_val_, diff_,                      \
                   static_cast<double>(tol));                                      \
    }                                                                              \
  } while (0)

#define ASSERT_TRUE(cond)                                                          \
  do {                                                                             \
    if (!(cond)) {                                                                 \
      ++::litenpu_test::FailureCount();                                            \
      std::fprintf(stderr, "  %s:%d: ASSERT_TRUE failed: %s\n", __FILE__, __LINE__,\
                   #cond);                                                         \
      return;                                                                      \
    }                                                                              \
  } while (0)

#define ASSERT_EQ(a, b)                                                            \
  do {                                                                             \
    if (!((a) == (b))) {                                                           \
      ++::litenpu_test::FailureCount();                                            \
      std::fprintf(stderr, "  %s:%d: ASSERT_EQ failed: %s == %s\n", __FILE__,      \
                   __LINE__, #a, #b);                                              \
      return;                                                                      \
    }                                                                              \
  } while (0)
