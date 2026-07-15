# Makefile for Phase 1 - best sequential DGEMM baseline.
#
# Default: build with icx if available, otherwise gcc.
#     make                       # picks the best compiler it can find
#     make CC=icx                # force Intel
#     make CC=gcc                # force GCC
#     make BS=128                # override the block size
#     make report                # also produce the Intel vectorisation report
#     make clean
#
# All compile commands are echoed so the report can quote them verbatim.

# ---- pick a compiler if the user did not -------------------------------------
ifeq ($(origin CC), default)
    ifneq ($(shell command -v icx 2>/dev/null),)
        CC := icx
    else ifneq ($(shell command -v icc 2>/dev/null),)
        CC := icc
    else
        CC := gcc
    endif
endif

# ---- tile size (compile-time) ------------------------------------------------
BS ?= 64

# ---- flag matrix --------------------------------------------------------------
COMMON   := -std=c11 -DNDEBUG -DBS=$(BS) -I../common
WARN     := -Wall -Wextra

ifneq (,$(findstring ic,$(CC)))
    # Intel oneAPI (icx / icc)
    OPT      := -O3 -xHost -qopt-zmm-usage=high
    REPORT   := -qopt-report=5 -qopt-report-file=gemm_serial.optrpt
    LIBS     :=
else ifneq (,$(findstring clang,$(CC)))
    OPT      := -O3 -march=native -ffast-math
    REPORT   := -fsave-optimization-record
    LIBS     :=
else
    # gcc fallback
    OPT      := -O3 -march=native -ffast-math -funroll-loops
    REPORT   := -fopt-info-vec-all=opt.txt
    LIBS     :=
endif

CFLAGS   := $(COMMON) $(WARN) $(OPT)
LDFLAGS  :=

# ---- targets -----------------------------------------------------------------
TARGET   := gemm_serial
SRC      := gemm_serial.c
HDR      := ../common/gemm_common.h

.PHONY: all clean report show

all: $(TARGET)

$(TARGET): $(SRC) $(HDR) Makefile
	@echo "==> $(CC) $(CFLAGS) $(SRC) -o $@ $(LIBS)"
	@$(CC) $(CFLAGS) $(SRC) -o $@ $(LIBS)
	@echo "==> built $@ with BS=$(BS), CC=$(CC)"

report: $(SRC) $(HDR) Makefile
	@echo "==> generating vectorisation report with $(CC)"
	@$(CC) $(CFLAGS) $(REPORT) $(SRC) -o $(TARGET) $(LIBS)
	@echo "==> report files:"
	@ls -la *.optrpt opt.txt 2>/dev/null || true

show:
	@echo "CC      = $(CC)"
	@echo "CFLAGS  = $(CFLAGS)"
	@echo "BS      = $(BS)"

clean:
	rm -f $(TARGET) *.o *.optrpt opt.txt *.opt.yaml
