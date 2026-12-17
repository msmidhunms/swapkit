class ListMemory:
    """Keeps notes in a Python list."""
    def __init__(self):
        self.notes: list[str] = []
    def save(self, text):
        self.notes.append(text)
    def search(self, query, k=5):
        return [n for n in self.notes if query.lower() in n.lower()][:k]

class UpperMemory(ListMemory):
    """Same, but stores notes in capitals, so you can see the swap."""
    def save(self, text):
        super().save(text.upper())

BACKENDS = {"list": ListMemory, "upper": UpperMemory}

def get_memory(name: str):
    return BACKENDS[name]()