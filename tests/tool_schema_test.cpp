#include "rad_test.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include "text/tool_schema.h"
#include "sample/gbnf.h"
#include "sample/vocab_view.h"
#include "server/adapters.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sstream>

using namespace rad;
using json = nlohmann::ordered_json;

namespace {
ChatFormat format(bool glimmer) {
    const std::filesystem::path base(RAD_CHAT_FIXTURES);
    std::ifstream input(glimmer ? base / "glimmer.jinja" : base / "qwen3.8/chat_template.jinja");
    std::ostringstream source; source << input.rdbuf();
    ChatFormat result; std::string why, refused;
    if (chat_format_from_template(source.str(), glimmer ? "<|begin_of_text|>" : "",
                                 glimmer ? "<|end_of_text|>" : "<|im_end|>",
                                 &result, &refused, &why) < 0 || !refused.empty())
        ::radtest::fail(__FILE__, __LINE__, why + refused);
    return result;
}

json tools() {
    return json::parse(R"([{"type":"function","function":{"name":"fetch","parameters":{
      "type":"object","properties":{
        "format":{"type":"string","enum":["text","json"]},
        "count":{"type":"integer","minimum":1,"maximum":9},
        "flag":{"type":"boolean"},
        "data":{"type":"object","properties":{"text":{"type":"string"}},"required":["text"]}
      },"required":["format","count"],"additionalProperties":false}}}])");
}

SimpleVocab vocabulary() {
    SimpleVocab v;
    for (int c = 32; c < 127; ++c) v.add(std::string(1, (char)c));
    v.add("\n"); v.add("<eos>", true);
    return v;
}

int admits(const std::string& grammar, const std::string& text) {
    const SimpleVocab v = vocabulary();
    std::unique_ptr<GbnfGrammar> g; std::string why;
    if (GbnfGrammar::create(grammar, "root", &v, false, {}, {}, &g, &why) < 0) {
        ::radtest::fail(__FILE__, __LINE__, why); return -1;
    }
    return g->accept_str(text) >= 0 && g->complete() ? 1 : 0;
}

std::string argument(const ChatFormat& f, const std::string& key, const std::string& value) {
    return f.arg_prefix + key + f.arg_name_suffix + f.arg_value_prefix + value + f.arg_value_suffix;
}
std::string call(const ChatFormat& f, const std::string& args, const std::string& name = "fetch") {
    return f.call_open + f.name_prefix + name + f.name_suffix + args + f.call_end + f.call_close;
}
ChatGrammar grammar(const ChatFormat& f, const json& ts, bool strict = true) {
    ChatGrammarRequest request; request.tools = &ts; request.strict_parameters = strict;
    ChatGrammar result; std::string why;
    if (chat_format_grammar(f, request, &result, &why) < 0)
        ::radtest::fail(__FILE__, __LINE__, why);
    return result;
}
} // namespace

TEST(strict_tool_grammars_enforce_the_schema_for_qwen_and_glimmer) {
    for (bool glimmer : {false, true}) {
        const ChatFormat f = format(glimmer);
        const json ts = tools();
        const auto g = grammar(f, ts);
        REQUIRE(!g.text.empty()); CHECK(g.lazy); CHECK(!g.trigger_words.empty());
        const auto fmt = argument(f, "format", "text"), count = argument(f, "count", "3");
        CHECK_EQ(admits(g.text, call(f, fmt + count)), 1);
        CHECK_EQ(admits(g.text, call(f, fmt + count + argument(f,"flag","true"))), 1);
        for (const auto& bad : {
            call(f, count), call(f, fmt), call(f, ""),
            call(f, argument(f,"format","xml") + count),
            call(f, fmt + argument(f,"count","\"3\"")),
            call(f, fmt + argument(f,"count","oops")),
            call(f, fmt + argument(f,"count","0")),
            call(f, fmt + argument(f,"count","10")),
            call(f, fmt + count + argument(f,"unknown","x")),
            call(f, fmt + fmt + count),
            call(f, fmt + count + argument(f,"flag","true") + argument(f,"flag","false")),
            call(f, fmt + count + argument(f,"flag","\"true\"")),
            call(f, fmt + count + argument(f,"data","{}")),
            call(f, fmt + count + argument(f,"data","{\"text\":3}")),
            call(f, fmt + count, "not_a_tool")
        }) CHECK_EQ(admits(g.text, bad), 0);
        CHECK_EQ(admits(g.text, call(f, fmt + count + argument(f,"data","{\"text\":\"OK\"}"))), 1);
    }
}

TEST(strict_tools_mask_illegal_tokens_and_restore_state_after_speculation) {
    for (bool glimmer : {false, true}) {
        const ChatFormat f = format(glimmer); const auto g = grammar(f, tools());
        const SimpleVocab v = vocabulary();
        std::unique_ptr<GbnfGrammar> state; std::string why;
        REQUIRE_EQ(GbnfGrammar::create(g.text,"root",&v,true,g.trigger_words,{},&state,&why),RAD_OK);
        auto feed = [&](const std::string& text) -> int {
            std::vector<int32_t> tokens;
            if (v.tokenize(text,&tokens) < 0) return RAD_E_INVAL;
            for (int32_t token : tokens) { const int st=state->accept_token(token); if (st<0) return st; }
            return RAD_OK;
        };
        CHECK_OK(feed("Reason freely before the tool call. "));
        CHECK(state->awaiting_trigger());
        const std::string prefix = f.call_open + f.name_prefix + "fetch" + f.name_suffix +
                                  f.arg_prefix + "format" + f.arg_name_suffix + f.arg_value_prefix;
        CHECK_OK(feed(prefix)); CHECK(!state->awaiting_trigger());
        std::vector<uint32_t> before((v.n_tokens()+31)/32), after(before.size());
        CHECK_OK(state->fill_mask(before.data(),before.size()));
        auto allowed = [&](int id) { return (before[id/32] >> (id%32)) & 1u; };
        CHECK(allowed('t'-32)); CHECK(allowed('j'-32)); CHECK(!allowed('x'-32));
        CHECK(!allowed(v.n_tokens()-1)); // cannot finish while required arguments are missing
        state->push_state(); CHECK_OK(feed("json"));
        CHECK_OK(state->rollback()); CHECK_OK(state->fill_mask(after.data(),after.size()));
        CHECK(before == after);
        CHECK_OK(feed("text" + f.arg_value_suffix + argument(f,"count","2") +
                      f.call_end + f.call_close));
        CHECK(state->complete());
    }
}

TEST(strict_json_arguments_escape_tag_delimiters_and_round_trip) {
    for (bool glimmer : {false, true}) {
        const ChatFormat f = format(glimmer); const json ts = tools(); const auto g = grammar(f, ts);
        const std::string first = argument(f,"format","text") + argument(f,"count","3");
        const std::string bad = call(f,first + argument(f,"data","{\"text\":\"<p>hello</p>\"}"));
        CHECK_EQ(admits(g.text,bad),0);
        const std::string good = call(f,first + argument(f,"data",R"({"text":"\u003cp>hello\u003c/p>"})"));
        CHECK_EQ(admits(g.text,good),1);
        std::shared_ptr<const ReplyFormat> rf; std::string why;
        REQUIRE_EQ(ReplyFormat::compile(f,&rf,&why),RAD_OK);
        ReplyOptions ro; ro.tools=&ts;
        if (glimmer) ro.generation_prompt="<|start|>assistant";
        std::shared_ptr<const ReplyParser> rp;
        REQUIRE_EQ(ReplyParser::create(rf,ro,&rp,&why),RAD_OK);
        const auto result = reply_parse(*rp,(glimmer ? " to=fetch<|message|>" : "") + good);
        REQUIRE_EQ(result.calls.size(),size_t(1));
        CHECK_EQ(json::parse(result.calls[0].arguments)["data"]["text"].get<std::string>(),std::string("<p>hello</p>"));
    }
}

TEST(strict_tool_schemas_refuse_unsupported_assertions_instead_of_relaxing_them) {
    const ChatFormat f = format(false);
    for (const auto& schema : {
        R"({"type":"string","pattern":"^x+$"})", R"({"type":"string","minLength":2})",
        R"({"type":"number","minimum":0})", R"({"type":"array","uniqueItems":true})",
        R"({"oneOf":[{"type":"string"},{"type":"string"}]})",
        R"({"type":"object","required":["missing"]})",
        R"({"type":"string","enum":["<![CDATA[x]]>"]})",
        R"({"type":"string","enum":["\nx"]})",
        R"({"type":"integer","minimum":9223372036854775808})"
    }) {
        json ts = tools(); ts[0]["function"]["parameters"]["properties"]["format"] = json::parse(schema);
        ChatGrammarRequest req; req.tools=&ts; req.strict_parameters=true;
        ChatGrammar g; std::string why;
        CHECK(chat_format_grammar(f,req,&g,&why)<0); CHECK(!why.empty());
    }
    json ts = tools();
    ts[0]["function"]["parameters"]["$defs"]["local"] = json::parse(R"({"type":"string","enum":["text","json"]})");
    ts[0]["function"]["parameters"]["properties"]["format"] = json::parse(R"({"$ref":"#/$defs/local"})");
    CHECK(!grammar(f,ts).text.empty());
    ts[0]["function"]["strict"] = true;
    CHECK_EQ(admits(grammar(f,ts,false).text,call(f,argument(f,"count","2"))),0);
}

TEST(strict_policy_controls_the_real_chat_bridge_and_keeps_auto_calls_lazy) {
    std::ifstream input(std::filesystem::path(RAD_CHAT_FIXTURES)/"qwen3.8/chat_template.jinja");
    std::ostringstream source; source << input.rdbuf();
    VocabBuild vb; vb.tokens={"a","<|im_end|>"}; vb.types={RAD_TT_NORMAL,RAD_TT_CONTROL};
    vb.eos=1; vb.chat_template=source.str();
    Vocab vocab; CHECK_OK(vocab.load(std::move(vb)));
    server::ChatTemplateBridge bridge; CHECK_OK(bridge.init(vocab));
    const json messages=json::array({{{"role","user"},{"content","Fetch three items."}}});
    json ts=tools();
    for (const std::string level : {"off","function","parameter"}) {
        server::ChatRenderOptions options; options.tool_strict_level=level;
        server::ChatRender render; std::string why;
        CHECK_OK(bridge.apply(messages,ts,options,&render,&why));
        CHECK_EQ(render.grammar.empty(),level=="off");
        CHECK_EQ(render.grammar_lazy,level!="off");
        if (level=="parameter") CHECK(render.grammar.find("arg-undeclared")==std::string::npos);
    }
    ts[0]["function"]["strict"]=true;
    server::ChatRenderOptions options; options.tool_strict_level="off";
    server::ChatRender render; std::string why;
    CHECK_OK(bridge.apply(messages,ts,options,&render,&why));
    CHECK(!render.grammar.empty()); CHECK(render.grammar_lazy);
    options.tool_choice="required"; options.tool_name="fetch";
    CHECK_OK(bridge.apply(messages,ts,options,&render,&why)); CHECK(!render.grammar_lazy);
}

TEST(strict_json_object_dialects_enforce_parameters_and_refuse_non_json_strings) {
    ChatFormat f; f.args_form=ChatArgs::Object; f.name_prefix="[CALL]";
    f.triggers={"[CALL]"};
    const auto g=grammar(f,tools());
    CHECK_EQ(admits(g.text,R"([CALL]fetch{"format":"text","count":2})"),1);
    CHECK_EQ(admits(g.text,R"([CALL]fetch{"format":"xml","count":2})"),0);
    CHECK_EQ(admits(g.text,R"([CALL]fetch{"count":2})"),0);
    f.object_string_open="<s>"; f.object_string_close="</s>";
    const json ts=tools(); ChatGrammarRequest req; req.tools=&ts; req.strict_parameters=true;
    ChatGrammar result; std::string why;
    CHECK(chat_format_grammar(f,req,&result,&why)<0);
}

TEST(strict_json_values_are_unicode_safe_and_finite_for_the_runtime_parser) {
    const ChatFormat f=format(false);
    json ts=tools();
    ts[0]["function"]["parameters"]["properties"]["data"]["properties"]["text"]["minLength"]=2;
    ts[0]["function"]["parameters"]["properties"]["data"]["properties"]["amount"]=json{{"type","number"}};
    const auto g=grammar(f,ts);
    const auto lead=argument(f,"format","text")+argument(f,"count","2");
    CHECK_EQ(admits(g.text,call(f,lead+argument(f,"data",R"({"text":"hi","amount":0.75})"))),1);
    CHECK_EQ(admits(g.text,call(f,lead+argument(f,"data",R"({"text":"hi","amount":1e999})"))),0);
    CHECK_EQ(admits(g.text,call(f,lead+argument(f,"data",R"({"text":"\ud800"})"))),0);
    CHECK_EQ(admits(g.text,call(f,lead+argument(f,"data",R"({"text":"\ud83d\ude00"})"))),0);
    // A real UTF-8 supplementary character is one character, not two UTF-16 escapes.
    CHECK_EQ(admits(g.text,call(f,lead+argument(f,"data","{\"text\":\"😀\"}"))),0);
    CHECK_EQ(admits(g.text,call(f,lead+argument(f,"data","{\"text\":\"😀a\"}"))),1);
}

RAD_TEST_MAIN()
