# Video Motion Intelligence

Detect moving object and stylize static background

<img src='./motion_detection_video.gif' title='Video Walkthrough' width='40%' alt='Video Walkthrough' />

## Setup and Run programs
Install OpenCV C++

```bash
sudo dnf install opencv opencv-devel
```

Note: Since dnf based opencv uses `GStreamer`, the output video has to be `.avi` format

Run a simple CPU program 

```bash
# compile
g++ test.cpp -o test `pkg-config --cflags --libs opencv4`

# run
./test <intput video> <output video name>

```

Run CPU+MPI program

```bash
# compile, mpicc won't work because of opencv is C++ based
mpic++ blur_mpi.cpp -o blur_mpi `pkg-config --cflags --libs opencv4`

# run with different number of processes
mpirun -np 4 ./blur_mpi <intput video> <output video name>
```

Run CPU+MPI+CUDA program

```bash
# compile using Makefile
make

# run
mpirun -np 4 ./blur_mpi <intput video> <output video name>
```

Run MPI on multi node gpu cluster

```bash
mpirun -np 8 --hostfile hostfile ./blur_mpi <input file> <output file>
```
