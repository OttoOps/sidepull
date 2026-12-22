// jitterentropy, in aws-lc, includes this header from Apple's SDK but uses
// nothing in it on arm64. Without it, aws-lc-sys leaves CPU jitter entropy out.
#include <time.h>
