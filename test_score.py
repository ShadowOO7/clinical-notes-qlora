import unittest
from score import parse, rouge, FIELDS, json

class Scoring(unittest.TestCase):
    def test_schema(self):
        obj = dict.fromkeys(FIELDS,'')
        self.assertEqual(parse(json.dumps(obj)),obj)
        for wrong in [dict(obj,extra=''),dict(obj,plan=None),{},[]]:
            self.assertIsNone(parse(json.dumps(wrong)))
        self.assertIsNone(parse('```json\n'+json.dumps(obj)+'\n```'))

    def test_lcs(self):
        obj = dict.fromkeys(FIELDS,'')
        a = dict(obj,plan='See on Friday.')
        b = dict(obj,plan='see friday')
        self.assertEqual(rouge(a,b),0.8)
        self.assertEqual(rouge(a,a),1)
        self.assertEqual(rouge(a,obj),0)
