#include <ap_int.h>

ap_int<16> add_numbers(ap_int<16> a, ap_int<16> b) {
    #pragma HLS INTERFACE s_axilite port=a
    #pragma HLS INTERFACE s_axilite port=b
    #pragma HLS INTERFACE s_axilite port=return

    ap_int<16> sum = a + b;
    return sum;
}
