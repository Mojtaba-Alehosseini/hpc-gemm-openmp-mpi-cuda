# Phase 4 CUDA. Default target is the Colab T4 (Turing, sm_75).
# Override with `make ARCH=multi` to also emit sm_60, or ARCH=sm_XX for another card.

NVCC  ?= nvcc
ARCH  ?= sm_75
TARGET := gemm_cuda
SRC    := gemm_cuda.cu

ifeq ($(ARCH),multi)
    GENCODE := -gencode arch=compute_60,code=sm_60 \
               -gencode arch=compute_75,code=sm_75
else
    GENCODE := -arch=$(ARCH)
endif

NVCCFLAGS := -O3 -std=c++14 $(GENCODE) --use_fast_math -Xcompiler "-Wall -Wextra"

.PHONY: all clean show
all: $(TARGET)

$(TARGET): $(SRC) Makefile
	@echo "==> $(NVCC) $(NVCCFLAGS) $(SRC) -o $@"
	@$(NVCC) $(NVCCFLAGS) $(SRC) -o $@
	@echo "==> built $@ ($(ARCH))"

show:
	@echo "NVCC=$(NVCC) ARCH=$(ARCH) NVCCFLAGS=$(NVCCFLAGS)"

clean:
	rm -f $(TARGET) *.o
