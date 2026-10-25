#include "rad_test.h"
#include "text/chat.h"
#include "text/chatfmt.h"
#include "text/chatparse.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <sstream>
using namespace rad;
TEST(glimmer_chat_renders_text_and_maps_openai_reasoning_effort) {
    std::ifstream input(std::filesystem::path(__FILE__).parent_path().parent_path()/"tests/data/chat/glimmer.jinja");
    std::ostringstream stream; stream<<input.rdbuf();
    REQUIRE(!stream.str().empty());
    ChatTemplate t;
    CHECK_OK(t.load(stream.str(),"<|begin_of_text|>","<|end_of_text|>"));
    using json=nlohmann::ordered_json;
    const json messages=json::array({{{"role","user"},{"content","Say hello."}}});
    for(const std::string effort:{"low","medium","high","xhigh"}) {
        ChatOptions o; o.template_kwargs["reasoning_effort"]=json(effort).dump();
        ChatPrompt p; CHECK_OK(t.apply(messages,json(),o,&p));
        CHECK(p.prompt.find("Reasoning strength: "+effort+".")!=std::string::npos);
        CHECK(p.prompt.find("Say hello.")!=std::string::npos);
    }
}

TEST(glimmer_tool_calls_render_and_parse_in_streaming_chunks) {
    std::ifstream input(std::filesystem::path(__FILE__).parent_path().parent_path()/"tests/data/chat/glimmer.jinja");
    std::ostringstream source; source<<input.rdbuf();
    ChatTemplate t; CHECK_OK(t.load(source.str(),"<|begin_of_text|>","<|end_of_text|>"));
    using json=nlohmann::ordered_json;
    const auto tools=json::parse(R"([{"type":"function","function":{"name":"get_weather","description":"Read the weather","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}])");
    const auto messages=json::parse(R"([{"role":"user","content":"Weather in Paris?"}])");
    ChatOptions opt; ChatPrompt prompt;
    CHECK_OK(t.apply(messages,tools,opt,&prompt));
    ChatFormat fmt; std::string refused,why;
    CHECK_OK(chat_format_from_template(source.str(),"<|begin_of_text|>","<|end_of_text|>",&fmt,&refused,&why));
    std::fprintf(stderr,"Glimmer format: %s\n",chat_format_describe(fmt).c_str());
    std::shared_ptr<const ReplyFormat> rf; CHECK_OK(ReplyFormat::compile(fmt,&rf,&why));
    ReplyOptions ro; ro.tools=&tools; ro.generation_prompt=prompt.generation_prompt;
    ro.terminators={"<|eot|>","<|eom|>"};
    std::shared_ptr<const ReplyParser> parser; CHECK_OK(ReplyParser::create(rf,ro,&parser,&why));
    REQUIRE(parser!=nullptr);
    const std::string reply=" to=get_weather<|message|><atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Paris</atem:parameter>\n</atem:invoke>\n</atem:function_calls><|eot|>";
    auto stream=parser->open();
    for(char c:reply) stream->feed(std::string(1,c),nullptr);
    stream->finish(nullptr);
    const auto& result=stream->message();
    REQUIRE_EQ(result.calls.size(),size_t(1));
    CHECK_EQ(result.content,std::string());
    CHECK_EQ(result.calls[0].name,std::string("get_weather"));
    CHECK_EQ(json::parse(result.calls[0].arguments),json::parse(R"({"city":"Paris"})"));
}

TEST(glimmer_recipient_envelopes_split_reasoning_and_content_at_every_chunk_width) {
    std::ifstream input(std::filesystem::path(__FILE__).parent_path().parent_path()/"tests/data/chat/glimmer.jinja");
    std::ostringstream source; source<<input.rdbuf();
    ChatFormat fmt; std::string refused,why;
    REQUIRE_EQ(chat_format_from_template(source.str(),"<|begin_of_text|>","<|end_of_text|>",&fmt,&refused,&why),RAD_OK);
    const auto markers=chat_format_markers(fmt);
    for (const char* marker : {"<|start|>","<|message|>","<|eom|>","<|eot|>"})
        CHECK(std::find(markers.begin(),markers.end(),marker)!=markers.end());
    std::shared_ptr<const ReplyFormat> rf; REQUIRE_EQ(ReplyFormat::compile(fmt,&rf,&why),RAD_OK);
    ReplyOptions ro; ro.generation_prompt="<|start|>assistant";
    std::shared_ptr<const ReplyParser> parser; REQUIRE_EQ(ReplyParser::create(rf,ro,&parser,&why),RAD_OK);
    const std::string reply=" to=self<|message|>Let me think.<|eom|><|start|>assistant to=user<|message|>Hello.<|eot|>";
    for(size_t width=1;width<=reply.size();++width) {
        auto stream=parser->open();
        for(size_t at=0;at<reply.size();at+=width) stream->feed(std::string_view(reply).substr(at,width),nullptr);
        stream->finish(nullptr);
        CHECK_EQ(stream->message().reasoning,std::string("Let me think."));
        CHECK_EQ(stream->message().content,std::string("Hello."));
        CHECK(stream->message().calls.empty());
    }
    ro.generation_prompt="<|start|>assistant to=user<|message|>";
    REQUIRE_EQ(ReplyParser::create(rf,ro,&parser,&why),RAD_OK);
    auto stream=parser->open(); stream->feed("Hello.",nullptr);
    CHECK_EQ(stream->message().content,std::string("Hello."));
    stream->finish(nullptr);
}
RAD_TEST_MAIN()
