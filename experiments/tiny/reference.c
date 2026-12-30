// Optional fixture generator. Build with -I pointing at the pinned upstream run.c.
#define TESTING
#include "run.c"

int main(void) {
    Transformer model;
    build_transformer(&model, "models/tiny/stories260K.bin");
    int seeds[] = {1, 317};
    for (int r = 0; r < 2; ++r) {
        int token = 1;
        int start = r == 0 ? 0 : 1;
        if (start) {
            forward(&model, 1, 0);
            token = seeds[r];
        }
        for (int pos = start; pos < start + 64; ++pos) {
            token = sample_argmax(forward(&model, token, pos), model.config.vocab_size);
            printf("%s%d", pos == start ? "" : " ", token);
            if (token == 1 || token == 2) break;
        }
        puts("");
    }
    free_transformer(&model);
}
