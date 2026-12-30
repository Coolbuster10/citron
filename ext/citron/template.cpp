/* Renders a model's own chat template with llama.cpp's Jinja, to compare the prompts written here with it. */
#include <ruby.h>
#include <exception>
#include <string>
#include "json.h"
#include "jinja/lexer.h"
#include "jinja/parser.h"
#include "jinja/runtime.h"
#include "jinja/value.h"

static std::string render(const std::string &source, const std::string &input) {
    jinja::lexer lexer;
    jinja::program program = jinja::parse_from_tokens(lexer.tokenize(source));
    jinja::context context(source);
    jinja::global_from_json(context, common_json::parse(input), false);
    jinja::runtime runtime(context);
    const jinja::value results = runtime.execute(program);
    std::string text;
    const auto parts = jinja::runtime::gather_string_parts(results);
    for (const auto &part : parts->val_str.parts) text += part.val;
    return text;
}

/* Template.render(source, json): the variables are a JSON object. */
static VALUE template_render(VALUE self, VALUE source, VALUE input) {
    StringValue(source);
    StringValue(input);
    VALUE result;
    bool failed = false;
    { /* no C++ object may be alive when Ruby raises */
        std::string text;
        try {
            text = render(std::string(RSTRING_PTR(source), RSTRING_LEN(source)), std::string(RSTRING_PTR(input), RSTRING_LEN(input)));
        } catch (const std::exception &error) {
            text = error.what();
            failed = true;
        }
        result = rb_utf8_str_new(text.data(), text.size());
    }
    if (failed) rb_raise(rb_eArgError, "%" PRIsVALUE, result);
    return result;
}

extern "C" void citron_init_template(VALUE module) {
    rb_define_singleton_method(rb_define_module_under(module, "Template"), "render", template_render, 2);
}
