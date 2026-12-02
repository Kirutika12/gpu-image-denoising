
NVCC = nvcc
CXX = g++

CXXFLAGS = -O2 -std=c++14
NVCCFLAGS = -O2 -std=c++14

OPENCV_CFLAGS = $(shell pkg-config --cflags opencv4)
OPENCV_LIBS = $(shell pkg-config --libs opencv4)

TARGET = image_denoise.exe

all: $(TARGET)

main.o: src/main.cpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -c src/main.cpp -o main.o

denoise_cpu.o: src/denoise_cpu.cpp
	$(CXX) $(CXXFLAGS) $(OPENCV_CFLAGS) -c src/denoise_cpu.cpp -o denoise_cpu.o

denoise_gpu.o: src/denoise_gpu.cu
	$(NVCC) $(NVCCFLAGS) $(OPENCV_CFLAGS) -c src/denoise_gpu.cu -o denoise_gpu.o

$(TARGET): main.o denoise_cpu.o denoise_gpu.o
	$(NVCC) main.o denoise_cpu.o denoise_gpu.o -o $(TARGET) $(OPENCV_LIBS)

clean:
	rm -f *.o $(TARGET)

.PHONY: all clean
