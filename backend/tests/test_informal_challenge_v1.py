import sys, unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'scripts/evaluation'))
from build_informal_challenge_v1 import edits, overlaps, replay, read_mappings
class ChallengeConstructionTests(unittest.TestCase):
    def test_multiple_edits_and_separation(self):
        gold=edits('ako ay mabait', 'ikaw ay mabuti')
        self.assertGreaterEqual(len(gold),2)
        self.assertTrue(overlaps(0,3,gold))
        self.assertFalse(overlaps(4,6,gold))
    def test_insertion_boundary_conservative(self):
        self.assertTrue(overlaps(0,3,[{'start':3,'end':3}]))
    def test_exact_inverse(self):
        self.assertEqual(replay('ndi ako',{'start':0,'end':3,'normalized':'hindi'}),'hindi ako')
    def test_mapping_membership_and_categories(self):
        import tempfile
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'m.csv'; p.write_text('mapping_id,informal,normalized,primary_noise_type,seen_status\na,ndi,hindi,ABBREVIATION,SEEN\nb,x,y,SLANG,SEEN_OR_UNKNOWN\n',encoding='utf-8')
            m=read_mappings(p)
            self.assertEqual(m['hindi'][0]['seen_status'],'SEEN')
            self.assertNotIn('y',m)
if __name__=='__main__': unittest.main()
