#pragma once
#include "http.h"

namespace rad {
struct Config;
namespace server {
/* Native API-only mode. Uses the same authentication, CORS and body limits as inference. */
Router disabled_model_routes(const std::string& model, const std::string& reason);
int serve_disabled_model(const Config& cfg);
}
}
