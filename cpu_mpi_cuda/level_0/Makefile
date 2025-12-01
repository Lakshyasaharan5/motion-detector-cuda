# ============================================================
# MPI + CUDA + OpenCV Build for Blur Program
# ============================================================

# Compilers
CXX  = mpicxx
CUDA = nvcc

# Flags
CXXFLAGS  = -O3 -std=c++11 `pkg-config --cflags opencv4`
CUDAFLAGS = -O3 -arch=sm_50 -Xcompiler -Wall

# Source Files
CPP_SRC  = blur_mpi.cpp
CUDA_SRC = blur_cuda.cu

# Object Files
OBJ_CPP  = blur_mpi.o
OBJ_CUDA = blur_cuda.o

# Output executable
EXEC = blur_mpi

# Directories
CUDA_INC = /usr/local/cuda/include
CUDA_LIB = /usr/local/cuda/lib64

# MPI directory 
MPI_LIB = /usr/lib64/openmpi/bin/

# Libraries
OPENCV_LIBS = `pkg-config --libs opencv4`

# ============================================================
# Build rules
# ============================================================

all: $(EXEC)

$(EXEC): $(OBJ_CPP) $(OBJ_CUDA)
	$(CXX) $(OBJ_CPP) $(OBJ_CUDA) -o $(EXEC) \
        -L$(MPI_LIB) -lmpi \
        -L$(CUDA_LIB) -lcudart \
        $(OPENCV_LIBS)

$(OBJ_CPP): $(CPP_SRC)
	$(CXX) -c $(CPP_SRC) -o $(OBJ_CPP) $(CXXFLAGS)

$(OBJ_CUDA): $(CUDA_SRC)
	$(CUDA) -c $(CUDA_SRC) -o $(OBJ_CUDA) -I$(CUDA_INC) $(CUDAFLAGS)

clean:
	rm -f $(OBJ_CPP) $(OBJ_CUDA) $(EXEC)

