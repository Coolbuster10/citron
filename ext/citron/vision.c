#include "bindings.h"
#include <ruby/thread.h>
#include <stdlib.h>
#include <string.h>
#undef DEPRECATED
#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"

/* The vision encoder (llama.cpp mtmd, on the CPU). Encoding one image returns
 * the chunks mtmd makes of a lone media marker: the text tokens it places
 * around the image, and the image rows with their (t, h, w) position offsets. */

static VALUE vision_class;

typedef struct { mtmd_context *ctx; size_t width; } Vision;

static void free_context(void *ptr) {
    Vision *v = ptr;
    if (v->ctx) mtmd_free(v->ctx);
    xfree(ptr);
}

static const rb_data_type_t context_type = {
    "Citron::Vision::Context", {NULL, free_context}, NULL, NULL, RUBY_TYPED_FREE_IMMEDIATELY
};

static Vision *vision(VALUE value) {
    Vision *v;
    TypedData_Get_Struct(value, Vision, &context_type, v);
    if (!v->ctx) rb_raise(rb_eIOError, "vision encoder is closed");
    return v;
}

/* width: the text model's embedding length (a vocab-only model does not know it). */
static VALUE vision_open(VALUE self, VALUE path, VALUE vocab, VALUE width, VALUE threads) {
    struct mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.print_timings = false;
    params.warmup = false;
    params.n_threads = NUM2INT(threads);
    const struct llama_model *model = citron_vocab_model(vocab);
    Vision *v;
    VALUE result = TypedData_Make_Struct(vision_class, Vision, &context_type, v);
    v->width = NUM2SIZET(width);
    v->ctx = mtmd_init_from_file(StringValueCStr(path), model, params);
    if (!v->ctx) rb_raise(rb_eIOError, "could not open the vision projector");
    if (!mtmd_support_vision(v->ctx) || !mtmd_decode_use_mrope(v->ctx))
        rb_raise(rb_eArgError, "expected a vision projector with M-RoPE positions");
    return result;
}

static VALUE vision_close(VALUE self, VALUE value) {
    Vision *v;
    TypedData_Get_Struct(value, Vision, &context_type, v);
    if (v->ctx) mtmd_free(v->ctx);
    v->ctx = NULL;
    return Qnil;
}

struct encode_job {
    mtmd_context *ctx;
    unsigned char *bytes;
    size_t length;
    mtmd_input_chunks *chunks;
    const char *error;
};

static void *encode_without_gvl(void *arg) {
    struct encode_job *job = arg;
    struct mtmd_helper_bitmap_wrapper image =
        mtmd_helper_bitmap_init_from_buf(job->ctx, job->bytes, job->length, false, mtmd_helper_init_opt_default());
    if (!image.bitmap) { job->error = "unsupported or corrupt image"; return NULL; }
    if (image.video_ctx) mtmd_helper_video_free(image.video_ctx);
    const char *marker = mtmd_default_marker();
    struct mtmd_input_text text = {marker, strlen(marker), false, true};
    const mtmd_bitmap *bitmaps[] = {image.bitmap};
    job->chunks = mtmd_input_chunks_init();
    if (mtmd_tokenize(job->ctx, job->chunks, &text, bitmaps, 1) != 0) job->error = "image preprocessing failed";
    for (size_t i = 0; !job->error && i < mtmd_input_chunks_size(job->chunks); ++i) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(job->chunks, i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_TEXT && mtmd_encode_chunk(job->ctx, chunk) != 0)
            job->error = "image encoding failed";
        /* One image per call: its rows stay in the context's output buffer. */
    }
    mtmd_bitmap_free(image.bitmap);
    return NULL;
}

/* Returns [[:text, [ids]], [:image, rows (float32), positions (uint32 t,h,w per row), n_pos], ...]. */
static VALUE vision_encode(VALUE self, VALUE value, VALUE data) {
    Vision *v = vision(value);
    struct encode_job job = {v->ctx, NULL, 0, NULL, NULL};
    StringValue(data);
    job.length = RSTRING_LEN(data);
    job.bytes = malloc(job.length ? job.length : 1);
    if (!job.bytes) rb_raise(rb_eNoMemError, "image buffer");
    memcpy(job.bytes, RSTRING_PTR(data), job.length);
    rb_thread_call_without_gvl(encode_without_gvl, &job, RUBY_UBF_IO, NULL);
    free(job.bytes);
    VALUE parts = rb_ary_new();
    int images = 0;
    for (size_t i = 0; !job.error && i < mtmd_input_chunks_size(job.chunks); ++i) {
        const mtmd_input_chunk *chunk = mtmd_input_chunks_get(job.chunks, i);
        enum mtmd_input_chunk_type type = mtmd_input_chunk_get_type(chunk);
        if (type == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n;
            const llama_token *ids = mtmd_input_chunk_get_tokens_text(chunk, &n);
            VALUE list = rb_ary_new_capa((long)n);
            for (size_t j = 0; j < n; ++j) rb_ary_push(list, INT2NUM(ids[j]));
            rb_ary_push(parts, rb_ary_new_from_args(2, ID2SYM(rb_intern("text")), list));
        } else if (type == MTMD_INPUT_CHUNK_TYPE_IMAGE && images++ == 0) {
            const mtmd_image_tokens *tokens = mtmd_input_chunk_get_tokens_image(chunk);
            size_t n = mtmd_input_chunk_get_n_tokens(chunk);
            size_t width = v->width;
            VALUE rows = rb_str_new((const char *)mtmd_get_output_embd(job.ctx), (long)(n*width*sizeof(float)));
            VALUE positions = rb_str_buf_new((long)(n*3*sizeof(uint32_t)));
            for (size_t j = 0; j < n; ++j) {
                struct mtmd_decoder_pos p = mtmd_image_tokens_get_decoder_pos(tokens, 0, j);
                uint32_t thw[3] = {p.t, p.y, p.x};
                rb_str_cat(positions, (const char *)thw, sizeof(thw));
            }
            rb_ary_push(parts, rb_ary_new_from_args(4, ID2SYM(rb_intern("image")), rows, positions,
                                                    LONG2NUM(mtmd_input_chunk_get_n_pos(chunk))));
        } else {
            job.error = "expected one image";
        }
    }
    if (job.chunks) mtmd_input_chunks_free(job.chunks);
    if (job.error) rb_raise(rb_eArgError, "%s", job.error);
    return parts;
}

void citron_init_vision(VALUE citron) {
    VALUE vision = rb_define_module_under(citron, "Vision");
    vision_class = rb_define_class_under(vision, "Context", rb_cObject);
    rb_undef_alloc_func(vision_class);
    rb_define_singleton_method(vision, "native_open", vision_open, 4);
    rb_define_singleton_method(vision, "native_close", vision_close, 1);
    rb_define_singleton_method(vision, "native_encode", vision_encode, 2);
}
