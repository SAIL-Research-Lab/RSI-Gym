"""Expose the action array expected by native Pi0.5 clients that unbatch it themselves."""


class ActionRPC:
    def __init__(self, rpc):
        self.rpc = rpc

    def close(self):
        self.rpc.close()

    def call(self, method, *args, **kwargs):
        response = self.rpc.call(method, *args, **kwargs)
        return response["actions"] if method == "vla.predict" else response
