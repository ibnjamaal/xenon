"""HTTP-shaped errors. Every error carries a status, an OpenAI-style message
and a type string, so the server can answer any route in the same envelope
the OpenAI API uses: {"error": {"message": ..., "type": ..., "code": ...}}.
"""


class HttpError(Exception):
    def __init__(self, status: int, message: str, type_: str = "server_error", code: str | None = None):
        super().__init__(message)
        self.status = status
        self.message = message
        self.type = type_
        self.code = code

    def body(self) -> dict:
        err = {"message": self.message, "type": self.type}
        if self.code:
            err["code"] = self.code
        return {"error": err}


def model_not_found(model: str, known: list[str]) -> HttpError:
    hint = ", ".join(sorted(known)) if known else "none registered"
    return HttpError(404, f"The model `{model}` does not exist here (registered: {hint})",
                     "invalid_request_error", "model_not_found")


def wrong_route(model: str, task: str, route: str) -> HttpError:
    return HttpError(400, f"'{model}' is a {task} model: it answers on its own route, not on {route}",
                     "invalid_request_error")


def not_implemented(what: str, why: str) -> HttpError:
    return HttpError(501, f"{what}: {why}", "server_error", "not_implemented")
