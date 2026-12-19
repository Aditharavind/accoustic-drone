"""The portable Windows build keeps audio checks local."""
MODEL = "Offline"
class GptChecker:
    def __init__(self,*args,**kw):
        self.result = {"verdict":"OFF"}
    def set_key(self,*args):
        pass
    def set_on(self,*args):
        pass
