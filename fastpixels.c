/* The per-pixel work of a full-screen video, for fastpixels.py. RGB565 pixels throughout. */
#include <stdint.h>
#include <stdlib.h>

/* Light a picture: four tables of 65536 colours, one per cell of a 2x2 dither. */
void light(const uint16_t *source, uint16_t *image, const uint16_t *tables, long width, long height)
{
    for (long y = 0; y < height; y++) {
        const uint16_t *even = tables + (y & 1)*2*65536, *odd = even + 65536;
        long x = 0;
        for (; x + 1 < width; x += 2) {
            image[x] = even[source[x]];
            image[x + 1] = odd[source[x + 1]];
        }
        if (x < width)
            image[x] = even[source[x]];
        source += width;
        image += width;
    }
}

/* Pass the pixels under a small shape through a table, with the shape at each of these places. */
void stamp(uint16_t *image, long width, long height, const int32_t *left, const int32_t *top, long places,
           const int32_t *across, const int32_t *down, long points, const uint16_t *table)
{
    for (long i = 0; i < places; i++)
        for (long j = 0; j < points; j++) {
            long x = (long)left[i] + across[j], y = (long)top[i] + down[j];
            if (x >= 0 && x < width && y >= 0 && y < height) {
                uint16_t *pixel = image + y*width + x;
                *pixel = table[*pixel];
            }
        }
}

/* Mix two pictures, share/32 of the second. Spreads a pixel's fields apart to blend them at once. */
void blend(const uint16_t *first, const uint16_t *second, uint16_t *image, long count, uint32_t share)
{
    for (long i = 0; i < count; i++) {
        uint32_t a = (first[i] | (uint32_t)first[i] << 16) & 0x07E0F81F;
        uint32_t b = (second[i] | (uint32_t)second[i] << 16) & 0x07E0F81F;
        uint32_t c = ((a*(32 - share) + b*share) >> 5) & 0x07E0F81F;
        image[i] = (uint16_t)(c | c >> 16);
    }
}

static inline uint32_t within(float level, float most)
{
    return level <= 0 ? 0 : level >= most ? (uint32_t)most : (uint32_t)level;
}

/* Lay a light over a part of a picture: each colour level becomes level*keep + add. The layer holds keep and
   the three to add for each pixel. Where the scene's frame differs from its first by more than a couple of
   levels, something is passing in front, and the pixel stays. */
void overlay(uint16_t *image, const uint16_t *frame, const uint16_t *first, const float *layer,
             long stride, long width, long height)
{
    for (long y = 0; y < height; y++, image += stride, layer += 4*width) {
        for (long x = 0; x < width; x++) {
            const float *light = layer + 4*x;
            uint32_t v = image[x];
            if (light[0] == 1)
                continue;
            if (frame) {
                int32_t a = frame[y*stride + x], b = first[y*stride + x];
                if (labs((a >> 11) - (b >> 11)) > 2 || labs((a >> 5 & 63) - (b >> 5 & 63)) > 4
                    || labs((a & 31) - (b & 31)) > 2)
                    continue;
            }
            image[x] = (uint16_t)(within((v >> 11)*light[0] + light[1], 31) << 11
                                  | within((v >> 5 & 63)*light[0] + light[2], 63) << 5
                                  | within((v & 31)*light[0] + light[3], 31));
        }
    }
}

/* 8-bit RGB to RGB565. An 8x8 pattern of thresholds, 0 to 254, decides which way each pixel rounds. */
void pack(const uint8_t *rgb, uint16_t *image, const uint8_t *pattern, long width, long height)
{
    for (long y = 0; y < height; y++) {
        const uint8_t *thresholds = pattern + (y & 7)*8;
        for (long x = 0; x < width; x++, rgb += 3) {
            uint32_t t = thresholds[x & 7];
            /* (v + 1 + (v >> 8)) >> 8 is v/255, exactly, for the values here. */
            uint32_t r = rgb[0]*31 + t, g = rgb[1]*63 + t, b = rgb[2]*31 + t;
            r = (r + 1 + (r >> 8)) >> 8;
            g = (g + 1 + (g >> 8)) >> 8;
            b = (b + 1 + (b >> 8)) >> 8;
            *image++ = (uint16_t)(r << 11 | g << 5 | b);
        }
    }
}

static inline int32_t clip(int32_t v)
{
    return v < 0 ? 0 : v > 255*256 ? 255*256 : v;
}

/* A picture as video files keep it (planar 4:2:0, BT.709, limited range) to RGB565, dithered like pack.
 * The chroma, a quarter of the size, is interpolated. Even width and height only.
 * row has room for 2*(width/2 + 1) numbers. */
void pack_video(const uint8_t *planes, uint16_t *image, const uint8_t *pattern, long width, long height, int32_t *row)
{
    const long half = width/2;
    const uint8_t *luma = planes, *blue = planes + width*height, *red = blue + half*(height/2);
    int32_t *u = row, *v = row + half + 1;
    for (long y = 0; y < height; y++) {
        /* Chroma rows lie between two luma rows: 3 parts of the nearer one, 1 of the other. */
        long near = y/2, far = near + (y & 1 ? 1 : -1);
        if (far < 0 || far >= height/2)
            far = near;
        for (long x = 0; x < half; x++) {
            u[x] = 3*blue[near*half + x] + blue[far*half + x] - 4*128;
            v[x] = 3*red[near*half + x] + red[far*half + x] - 4*128;
        }
        u[half] = u[half - 1];
        v[half] = v[half - 1];
        const uint8_t *thresholds = pattern + (y & 7)*8;
        for (long x = 0; x < width; x++) {
            long i = x >> 1, j = i + (x & 1);
            int32_t cb = u[i] + u[j], cr = v[i] + v[j];  /* times 8 */
            int32_t l = (luma[x] - 16)*4769;             /* 1.164384, times 4096 */
            /* Each colour times 256, so that its fraction counts in the dither too. */
            uint32_t r = clip((l + cr*918) >> 4), g = clip((l - cb*109 - cr*273) >> 4), b = clip((l + cb*1082) >> 4);
            uint32_t t = thresholds[x & 7];
            r = (r*31 >> 8) + t;
            g = (g*63 >> 8) + t;
            b = (b*31 >> 8) + t;
            r = (r + 1 + (r >> 8)) >> 8;
            g = (g + 1 + (g >> 8)) >> 8;
            b = (b + 1 + (b >> 8)) >> 8;
            image[x] = (uint16_t)(r << 11 | g << 5 | b);
        }
        luma += width;
        image += width;
    }
}
