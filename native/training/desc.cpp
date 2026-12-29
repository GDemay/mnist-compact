#include "desc.hpp"
extern "C" void grid(std::uint8_t *x, float *outs, int n, int cols, int rows, float sx, float sy, float width, int smooth,float turn){
 for(int i=0;i<n;++i) measure(x+i*784,cols,(float(*)[6])(outs+i*cols*rows*6),rows,sx,sy,width,smooth,turn);
}
