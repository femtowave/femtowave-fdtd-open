// CI only: stand-ins for the two CUDA scenes, so that the driver and the pbc-oblique scene can be built and run on a
// CPU runner (no GPU, no CUDA). They refuse to run, loudly.
#include <cstdio>
namespace fdtd_scene_pbc  { int scene_main(int, char**) { std::fprintf(stderr, "CI CPU build: scene pbc needs CUDA\n"); return 3; } }
namespace fdtd_scene_open { int scene_main(int, char**) { std::fprintf(stderr, "CI CPU build: scene openspace needs CUDA\n"); return 3; } }
