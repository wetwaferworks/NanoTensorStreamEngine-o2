# For Master Chief's GPU queue: two CUDA checks from the round 7 and Elfie review fixes

From the NTSE review-fix lane, 30 Nov 2026. Queue these after the SuperNemo throughput runs. Each needs JD's GPU go. Neither has been run on a GPU yet.

## 1. test_sn_cuda_close (Archie round 7, sn_cuda.c, scratch commit 3f82e87)

- Build: `supernemo\build.bat` now builds `test_sn_cuda_close.exe`.
- Run from supernemo\: `test_sn_cuda_close.exe [budget_mb]` (default 64 MB of VRAM). With CUDA_PATH set, or SN_NVRTC pointing at nvrtc64_*.dll, the run also covers the full-path NVRTC load.
- It opens and closes the CUDA lane three times. After each close:
  - PASS requires device 0's primary context to be inactive (cuDevicePrimaryCtxGetState).
  - PASS requires that no nvrtc* module is still loaded in the process.
  - A NOTE line says whether nvcuda.dll stayed resident. That is allowed and does not fail the test.
- Expected at head: all PASS, exit 0.
- Optional before-fix check: build the same test against f303ff2's sn_cuda.c, which neither releases the context nor unloads the libraries. The context and NVRTC checks should FAIL.
- Without a GPU it prints `SKIP no CUDA lane on this machine: ...` and exits 0 (confirmed on the box).
- Please report: GPU name, driver, NVRTC dll name, the PASS/FAIL lines, exit code, and the commit.

## 2. E3: accel GPU self-test slot bound and calibration key (Elfie 27 Nov review, scratch commit 6eb55b6)

- The host half is already tested: `accel\bin\test_nemo_selftest_slots.exe` gives 10 PASS / 0 FAIL on the box. The remaining half is GPU only.
- Run the CUDA engine once with `--recalibrate` (`accel\bin\nemo-engine-cuda.exe`). nemo_calib then runs nemo_gpu_selftest over the three synthetic shapes (two correctness shapes and the throughput shape).
- Expected: the CUDA lane passes calibration, with no crash and no heap error. The calibration file is rewritten with CALIB_VERSION 2 and a key that includes the kernel digest. A second launch reads the cache (cached=1) and does not recalibrate.
- Optional: rebuild after a whitespace-only kernel source edit. The key should change and one recalibration should follow.
- Please report the same details as for check 1, plus the calibration file's key line before and after.

Rules as usual: below-normal priority, label timings with the machine name, no push.
