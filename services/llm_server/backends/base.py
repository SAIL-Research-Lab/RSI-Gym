"""Protocol details used by the shared model gateway."""
from abc import ABC, abstractmethod


class Backend(ABC):
    @abstractmethod
    def headers(self, key, incoming):
        pass

    @abstractmethod
    def usage(self, body):
        """Return disjoint cumulative input/cache/output token quantities."""
