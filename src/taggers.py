from FeaturesExtraction import *
from hmm import *
from crf import *
import CharSet
import codecs
import nltk
import sys
from collections import defaultdict
import re

RESULT_DIR = '..' + os.sep + 'results'

sentence_tokenizer = nltk.PunktSentenceTokenizer()
word_tokenizer = nltk.PunktWordTokenizer()


def separate(_str, n):
    if n == 1:
        l = [_chr for _chr in _str if _chr != '_']
    else:
        l = []
        for i in range(len(_str) - n + 1):
            l.append(_str[i: i + n])

    return l


class HMMTagger(object):
    def __init__(self, n=3, flg=False):
        self.RESULT_DIR = RESULT_DIR + os.sep + 'HMM'
        self.FEATURES_DIR = FEATURES_DIR + os.sep + 'HMM'
        self.hmm_features_extractor = HMMFeaturesExtractor()
        self.n = n
        self.flg = flg
        self.model = self.charge(self.n)
        self.model1 = self.charge(1)
        self.RESULT_DIR += os.sep
        if flg:
            self.RESULT_DIR += 'another_transitions'
        else:
            self.RESULT_DIR += 'normal_transitions'
        if not os.path.exists(self.RESULT_DIR):
            os.mkdir(self.RESULT_DIR)
        self.RESULT_DIR += os.sep + str(n)
        if not os.path.exists(self.RESULT_DIR):
            os.mkdir(self.RESULT_DIR)



    def pd(self, values, samples):
        d = {}
        for value, item in zip(values, samples):
            d[item] = value
        return DictionaryProbDist(d)

    def cpd(self, array, conditions, samples):
        d = {}
        for values, condition in zip(array, conditions):
            d[condition] = self.pd(values, samples)

        return DictionaryConditionalProbDist(d)

    def charge(self, n=3):
        o, b, a, pi, omega = self.hmm_features_extractor.charge_all(n, self.flg)
        a = self.cpd(a, omega, omega)
        b = self.cpd(b, omega, o)
        pi = self.pd(pi, omega)

        model = HMM(symbols=o, states=omega, transitions=a, outputs=b, priors=pi)

        return model

    def assign_labels_str(self, _str, words=False):
        if _str == '':
            return None

        #_str = codecs.decode(_str, 'utf-8')
        with codecs.open('tmp_file', 'w', 'utf-8') as tmp_file:
            tmp_file.write(_str)

        add_spaces('tmp_file')
        with codecs.open('tmp_file.seg', 'r', 'utf-8') as tmp_file:
            _str = tmp_file.read()

        os.remove('tmp_file')
        os.remove('tmp_file.seg')

        _frs, _list = extract_str_features(_str, self.n, words)

        p_list, l_list, g_list = [], [], []

        for idx in range(len(_list)):

            if _list[idx] not in self.model:
                if len(g_list):
                    p_list.append(g_list)
                    l_list += self.model.best_path(g_list)
                    g_list = []

                ls = separate(_list[idx], 1)
                lp = []
                if len(ls):
                    lp = self.model1.best_path(ls)

                p_list.append(ls)

                best = {}
                _max, tag = 0, None

                for item in lp:
                    best[item] = 1 if item not in best else best[item] + 1
                    if best[item] > _max:
                        _max, tag = best[item], item

                l_list.append(tag)

            else:
                g_list.append(_list[idx])

        if len(g_list):
            p_list.append(g_list)
            l_list += self.model.best_path(g_list)


        #      tags    features
        print l_list, _list
        return l_list, _list

    def assign_labels_doc(self, path):
        if not os.path.exists(path):
            return None

        with codecs.open(path, 'r', 'utf-8') as input_file:
            all_doc = input_file.read()

        sentences = sentence_tokenizer.tokenize(all_doc)

        tags = []
        features = []

        for sentence in sentences:
            tgs, ftrs = self.assign_labels_str(sentence)
            tags.append(tgs)
            features.append(ftrs)

        return sentences, tags, features

    def assign_labels_text(self, txt):
        sentences = sentence_tokenizer.tokenize(txt)

        tags = []
        for sentence in sentences:
            tags.append(self.assign_labels_str(sentence))

        return sentences, tags

    def assign_labels_collection(self, _path):

        nm = _path.split(os.sep)[-1]
        old_result_dir = self.RESULT_DIR

        if not nm in dircache.listdir(self.RESULT_DIR):
            os.mkdir(self.RESULT_DIR + os.sep + nm)

        self.RESULT_DIR = self.RESULT_DIR + os.sep + nm

        for _name in dircache.listdir(_path):
            print _name

            n_path = _path + os.sep + _name

            sentences, tags, features = self.assign_labels_doc(n_path)
            with codecs.open(self.RESULT_DIR + os.sep + _name + '.sentences', 'w', 'utf-8') as sntncs, \
                codecs.open(self.RESULT_DIR + os.sep + _name + '.tags', 'w', 'utf-8') as tgs, \
                codecs.open(self.RESULT_DIR + os.sep + _name + '.features', 'w', 'utf-8') as frs:
                for idx in range(len(sentences)):
                    sntncs.write(sentences[idx] + '\n')
                    for tg in tags[idx]:
                        tgs.write(str(tg) + ' ')
                    tgs.write('\n')
                    for fr in features[idx]:
                        frs.write(fr + ' ')
                    frs.write('\n')

        self.RESULT_DIR = old_result_dir

    def __del__(self):
        self.model = None



class CRFTagger(object):
    def __init__(self, n=3):
        self.RESULT_DIR = RESULT_DIR + os.sep + 'CRF'
        self.FEATURES_DIR = FEATURES_DIR + os.sep + 'CRF'
        self.n = n

        word_data = []
        label_data = []
        all_labels = set()
        word_sets = defaultdict(set)
        obsrvs = set()

        #with codecs.open(self.FEATURES_DIR + os.sep + 'features', 'r', 'utf-8') as training_file:
        with codecs.open(self.FEATURES_DIR + os.sep + str(self.n) + os.sep + 'features', 'r', 'utf-8') as training_file:
        #with codecs.open('mio.txt', 'r', 'utf-8') as training_file:
            for line in training_file:
                words, labels = [], []

                for token in line.strip().split():
                    word, label = token.split('/')
                    all_labels.add(label)
                    word_sets[label].add(word.lower())
                    obsrvs.add(word.lower())
                    words.append(word.lower())
                    labels.append(label)

                word_data.append(words)
                label_data.append(labels)

        labels = list(all_labels)
        lbls = [START] + labels + [END]

        transition_functions = [lambda yp, y, x_v, i, _yp=_yp, _y=_y: 1 if yp == _yp and y == _y else 0 for _yp in
                                lbls[: -1] for _y in lbls[1:]]

        def set_membership(tag):
            def fun(yp, y, x_v, i):
                if i < len(x_v) and x_v[i].lower() in word_sets[tag]:
                    return 1
                return 0

            return fun

        observation_functions = [set_membership(t) for t in word_sets]

        misc_functions = [lambda yp, y, x_v, i: 1 if i < len(x_v) and re.match('^[^0-9a-zA-Z]+$', x_v[i]) else 0,
                          lambda yp, y, x_v, i: 1 if i < len(x_v) and re.match('^[A-Z\.]+$', x_v[i]) else 0,
                          lambda yp, y, x_v, i: 1 if i < len(x_v) and re.match('^[0-9\.]+$', x_v[i]) else 0]


        tagval_functions = [
            lambda yp, y, x_v, i, _y=_y, _x=_x: 1 if i < len(x_v) and y == _y and x_v[i].lower() == _x else 0 for _y in
            labels for _x in obsrvs]

        self.model = CRF(labels=labels,
                         feature_functions=transition_functions + tagval_functions + observation_functions + misc_functions)
        vectorised_x_vecs, vectorised_y_vecs = self.model.create_vector_list(word_data, label_data)
        l = lambda theta: self.model.neg_likelihood_and_deriv(vectorised_x_vecs, vectorised_y_vecs, theta)

        #print 'Minimizing'
        def print_value(theta):
            #print self.model.neg_likelihood_and_deriv(vectorised_x_vecs, vectorised_y_vecs, theta)
            pass

        val = optimize.fmin_l_bfgs_b(l, self.model.theta, callback=print_value)
        theta, _, _ = val
        self.model.theta = theta

    def predict_str_labels(self, _str, words=False):

        _str = codecs.decode(_str, 'utf-8')
        frs, _list = extract_str_features(_str, n=self.n)

        return self.model.predict(_list)

        #print self.model.predict(['est', 'to_', 'is_', 'thi', 'is_', 'a', '_th', 'est', 'to_'])


def main():
    #hmm_tagger = HMMTagger()
    #print hmm_tagger.assign_labels_str(u'fue')
    print 'beginning'
    crf_tagger = CRFTagger()
    print crf_tagger.predict_str_labels('esto is shit')

    #for _name in dircache.listdir(DOCS_DIR):
    #    print 'on', _name
    #    n_name = DOCS_DIR + os.sep + _name
    #    if 'UE' in _name and os.path.isdir(n_name):
    #        hmm_tagger.assign_labels_collection(n_name)

if __name__ == '__main__':
    main()