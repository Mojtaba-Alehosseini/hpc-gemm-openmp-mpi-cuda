# Phase 3 MPI variant. Uses mpiicc/mpiicx on SW2, mpicc fallback.

ifeq ($(origin CC), default)
    ifneq ($(shell command -v mpiicx 2>/dev/null),)
        CC := mpiicx
    else ifneq ($(shell command -v mpiicc 2>/dev/null),)
        CC := mpiicc
    else
        CC := mpicc
    endif
endif

BS ?= 64
COMMON := -std=c11 -DNDEBUG -DBS=$(BS) -I../common
WARN   := -Wall -Wextra

ifneq (,$(findstring mpiic,$(CC)))
    OPT    := -O3 -xHost -qopt-zmm-usage=high
    REPORT := -qopt-report=5 -qopt-report-file=mpi.optrpt
else
    OPT    := -O3 -march=native -ffast-math -funroll-loops
    REPORT := -fopt-info-vec-all=mpi_opt.txt
endif

CFLAGS := $(COMMON) $(WARN) $(OPT)

TARGET := gemm_mpi
SRC    := gemm_mpi.c
HDR    := ../common/gemm_common.h

.PHONY: all clean report show
all: $(TARGET)

$(TARGET): $(SRC) $(HDR) Makefile
	@echo "==> $(CC) $(CFLAGS) $(SRC) -o $@"
	@$(CC) $(CFLAGS) $(SRC) -o $@
	@echo "==> built $@ (CC=$(CC), BS=$(BS))"

report: $(SRC) $(HDR) Makefile
	$(CC) $(CFLAGS) $(REPORT) $(SRC) -o $(TARGET)

show:
	@echo "CC=$(CC) BS=$(BS) CFLAGS=$(CFLAGS)"

clean:
	rm -f $(TARGET) *.o *.optrpt mpi_opt.txt *.opt.yaml
