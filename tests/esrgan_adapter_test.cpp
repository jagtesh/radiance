#include "gen/esrgan_adapter.h"
#include "rad_test.h"

using namespace rad;
using namespace rad::gen;

TEST(esrgan_adapter_holds_admission_until_cancelled_work_retires) {
    std::mutex mu;
    std::condition_variable cv;
    bool entered = false, release = false;
    esrgan::Adapter adapter([&](const mm::FrameRGBA&, const std::atomic<bool>& cancel,
                                mm::FrameRGBA*, std::string*) {
        std::unique_lock lock(mu);
        entered = true;
        cv.notify_one();
        cv.wait(lock, [&] { return release; });
        return cancel.load() ? RAD_E_CANCELLED : RAD_OK;
    }, 1);
    auto hold = std::make_shared<int>(1);
    std::weak_ptr<int> weak = hold;
    auto first = std::make_shared<Ticket>();
    std::string why;
    REQUIRE_EQ(adapter.submit({}, first, hold, &why), RAD_OK);
    hold.reset();
    {
        std::unique_lock lock(mu);
        cv.wait(lock, [&] { return entered; });
    }
    auto queued = std::make_shared<Ticket>();
    REQUIRE_EQ(adapter.submit({}, queued, {}, &why), RAD_OK);
    CHECK_EQ(adapter.submit({}, std::make_shared<Ticket>(), {}, &why), RAD_E_STATE);
    CHECK_EQ(why, std::string("ESRGAN queue is full"));
    first->cancel.store(true);
    queued->cancel.store(true);
    CHECK(!weak.expired());
    {
        std::lock_guard lock(mu);
        release = true;
    }
    cv.notify_one();
    Image image;
    bool timeout = false;
    CHECK(!first->next(&image, 5000, &timeout));
    CHECK(!timeout);
    CHECK_EQ(first->status(), RAD_E_CANCELLED);
    CHECK(!queued->next(&image, 5000, &timeout));
    CHECK(!timeout);
    CHECK_EQ(queued->status(), RAD_E_CANCELLED);
}

TEST(esrgan_adapter_returns_the_evaluator_rgba_without_conversion) {
    esrgan::Adapter adapter([](const mm::FrameRGBA& in, const std::atomic<bool>&,
                               mm::FrameRGBA* out, std::string*) {
        *out = in;
        return RAD_OK;
    });
    auto ticket = std::make_shared<Ticket>();
    mm::FrameRGBA input{1, 1, {1, 2, 3, 4}};
    std::string why;
    REQUIRE_EQ(adapter.submit(input, ticket, {}, &why), RAD_OK);
    Image image;
    bool timeout = false;
    REQUIRE(ticket->next(&image, 5000, &timeout));
    CHECK_EQ(image.w, 1);
    CHECK_EQ(image.h, 1);
    CHECK_EQ(image.ch, 4);
    CHECK(image.px == input.rgba);
    CHECK(!ticket->next(&image, 5000, &timeout));
    CHECK(!timeout);
    CHECK_EQ(ticket->status(), RAD_OK);
}

RAD_TEST_MAIN()
