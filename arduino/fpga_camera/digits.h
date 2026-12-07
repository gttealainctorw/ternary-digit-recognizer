/*
 * digits: handwritten digit recognition with integer arithmetic.
 *
 * No libraries (only <stdint.h>), no dynamic memory and no floating point in
 * the network. Designed for the XIAO ESP32S3 and portable to an FPGA.
 *
 * Usage:
 *     uint8_t input[DIG_INPUTS];
 *     digits_preprocess(image, width, height, 0, input);   // 0: dark ink on paper
 *     int32_t margin;
 *     int digit = digits_classify(input, &margin);
 */
#ifndef DIGITS_H
#define DIGITS_H

#include <stdint.h>

#define DIG_INPUTS  196       /* 14 x 14 cells with values 0..4 */
#define DIG_CLASSES 10

/* Maximum image size (preprocessing uses 2 static buffers of this size). */
#ifndef DIG_MAX_WIDTH
#define DIG_MAX_WIDTH  160
#endif
#ifndef DIG_MAX_HEIGHT
#define DIG_MAX_HEIGHT 160
#endif

#ifdef __cplusplus
extern "C" {                  /* so it can be used from C++ (Arduino sketches) */
#endif

/*
 * Turns a grayscale image (width x height, row by row) into the 196 network
 * inputs. light_ink = 1 if the stroke is lighter than the background (as in
 * MNIST), 0 if it is darker (paper and camera).
 * Returns the number of ink pixels of the rescaled digit; 0 if there is no
 * digit (empty sheet: ink and paper less than DIG_MIN_CONTRAST levels apart)
 * or -1 if the image is larger than DIG_MAX_WIDTH x DIG_MAX_HEIGHT.
 */
int digits_preprocess(const uint8_t *image, int width, int height, int light_ink,
                      uint8_t input[DIG_INPUTS]);

/*
 * Returns the digit (0..9). If margin is not NULL, writes the difference
 * between the winner's score and the runner-up's: a small margin means doubt.
 */
int digits_classify(const uint8_t input[DIG_INPUTS], int32_t *margin);

#ifdef __cplusplus
}
#endif

#endif
