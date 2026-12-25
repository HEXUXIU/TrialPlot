import unittest
from pathlib import Path
from unittest.mock import patch
from uci_embedding_search_dev import search_index

class IndexQueryTest(unittest.TestCase):
    def test_invalid_input_never_opens_index_or_launches_backend(self):
        args=(Path("catalog"),Path("index"),"0"*64,Path("backend"),Path("model"))
        with patch("uci_embedding_search_dev.read_catalog",side_effect=AssertionError("must not read")):
            for goal,limit in (("",5),("世"*171,5),("idea",0),("idea",True),("idea",21)):
                with self.assertRaises(ValueError):
                    search_index(*args,goal,limit=limit)
