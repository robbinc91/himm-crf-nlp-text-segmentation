from taggers import *

def main():
    #hmm_tagger = HMMTagger(n = 0, flg = False)
    #for _name in dircache.listdir(DOCS_DIR):
    #    n_name = DOCS_DIR + os.sep + _name
    #    if 'UE' in _name and os.path.isdir(n_name):
    #        hmm_tagger.assign_labels_collection(n_name)
    #hmm_tagger.__del__()
    for i in range(1, 7):
        hmm_tagger = HMMTagger(n=i % 6, flg=True)
        for _name in dircache.listdir(DOCS_DIR):
            n_name = DOCS_DIR + os.sep + _name
            if 'UE' in _name and os.path.isdir(n_name):
                hmm_tagger.assign_labels_collection(n_name)
        hmm_tagger.__del__()
        

    #for _flg in [False, True]:
    #    for _n in range(1, 7):
    #        hmm_tagger = HMMTagger(n=_n % 6, flg=_flg)
    #        #print hmm_tagger.assign_labels_str(u'fue')
    #        for _name in dircache.listdir(DOCS_DIR):
    #            print 'on', _name
    #            n_name = DOCS_DIR + os.sep + _name
    #            if 'UE' in _name and os.path.isdir(n_name):
    #                hmm_tagger.assign_labels_collection(n_name)
    #        hmm_tagger.__del__()
    #print 'beginning'
    #crf_tagger = CRFTagger()
    #print crf_tagger.predict_str_labels('esto is shit')



if __name__ == '__main__':
    main()