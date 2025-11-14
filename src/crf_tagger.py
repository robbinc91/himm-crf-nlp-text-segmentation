
from CharSet import CharSet
from FeaturesExtraction import *
import nltk
import sys
from collections import defaultdict
import codecs
import re

from numpy import *

RESULT_DIR = '..' + os.sep + 'results'


sentences_tokenizer = nltk.PunktSentenceTokenizer()

class CRF(object):
    def __init__(self, labels, feature_functions, word_data, label_data):
        self.F = len(feature_functions)
        self.labels = [label for label in labels]
        self.feature_functions = [feature_function for feature_function in feature_functions]
        self.label_data = [lbl for lbl in label_data]
        self.word_data = [wrd for wrd in word_data]
        self.total_sum = 0
        self.vals = ['-', '+']


        self._array = ''
        #for i in range(self.F):
        #    self._array += '0'
        self.final_array = ''
        print 'we start training now'

        for _idx in range(len(self.word_data)):
            print 'training on line:', _idx + 1
            #self.put_vals2(0, len(self.word_data[_idx]), _idx, 0)
            self.put_vals(_idx)
        #print self.final_array
        #raw_input()

        print 'end of training'
        #print self.final_array
        

    def put_vals(self, current_idx):
    #print 'array:', self._array

        total_sm = 0

        for i in range(self.F):

            sm = 0

            for ii in range(1, len(self.word_data[current_idx])):
                sm += self.feature_functions[i](self.label_data[current_idx][ii - 1], self.label_data[current_idx][ii], self.word_data[current_idx], ii)
            tmp_idx = 0

            for ii in range(1, len(self.vals)):
                if sm * self._int(self.vals[ii]) > sm * self._int(self.vals[tmp_idx]):
                    tmp_idx = ii


            #self._array = ''.join([self._array[:i], str(self.vals[tmp_idx]), self._array[i + 1:]])
            self._array += self.vals[tmp_idx]
            total_sm += sm * self._int(self._array[i])

        if total_sm > self.total_sum:
            self.total_sum = total_sm
            self.final_array = self._array
        self._array = ''

    def _int(self, a):
        d = {'-': -1, '+': 1}
        return d[a]



    '''
    def put_vals2(self, idx, zeros, current_idx, _sum):

        if idx == self.F:
            #print 'array:', _array
            #print _array
            if _sum > self.total_sum:
                self.total_sum = _sum
                self.final_array = [element for element in self._array]
            return

        for i in range(idx, self.F):

            for j in range(len(self.vals)):
                if self._array[i] != self.vals[j]:
                    tmp = self._array[i]
                    if tmp == 0:
                        zeros -= 1

                    self._array[i] = self.vals[j]

                    tmp_sum = 0

                    for vec_idx in range(len(self.word_data[current_idx])):
                        prev_idx = vec_idx
                        if vec_idx > 0:
                            prev_idx -= 1
                        tmp_sum += self.feature_functions[idx](self.label_data[current_idx][prev_idx], self.label_data[current_idx][vec_idx], self.word_data[current_idx], vec_idx) * self._array[i]

                    self.put_vals2(i + 1, zeros, current_idx, _sum + tmp_sum)
                    self._array[i] = tmp
                    if tmp == 0:
                        zeros += 1
    '''
    def predict(self, symbols):

        N = len(self.labels)
        T = len(symbols)

        V = zeros((T, N))
        B = {}

        for t in range(T):

            if t == 0:
                for i in range(N):
                    state = self.labels[i]
                    for j in range(self.F):
                        #print 'feature_function:', state, state, symbols[t], self.feature_functions[j](state, state ,symbols, t) * self.final_array[j]
                        V[t, i] += self.feature_functions[j]('|-', state ,symbols, t)  * self._int(self.final_array[j])

                    B[t, state] = None

            else:

                for j in range(N):
                    sj = self.labels[j]


                    #---------------------------------------------------------------------------
                    for i in range(N):
                        si = self.labels[i]

                        best = None
                        sm = 0
                        for ii in range(self.F):
                            #print 'summing', self.feature_functions[ii](si, sj, symbols, t) * self._int(self.final_array[ii])
                            sm += self.feature_functions[ii](si, sj, symbols, t) * self._int(self.final_array[ii])
                        #print '-----'
                        if not best or sm > best[0]:
                            best = (sm, sj)
                    #------------------------------------------------------------------

                    '''
                    si = B[t - 1, sj]

                    best = None
                    sm = 0
                    for ii in range(self.F):
                        sm += self.feature_functions[ii](si, sj, symbols, t) * self.final_array[ii]
                    if not best or sm > best[0]:
                        best = (sm, si)
                    '''

                    V[t, j] = V[t - 1, j] + best[0]
                    B[t, sj] = best[1]
                    #print best[1]

        #for tt in B:
        #    print tt, B[tt]
        #raw_input()
        #print V
        #raw_input()


        best = None
        #print B
        #print V
        #raw_input()

        for i in range(N):
            val = V[T - 1, i]
            if not best or val > best[0]:
                best = (val, self.labels[i])

        current = best[1]
        sequence = [current]

        for t in range(T - 1, 0, -1):
            last = B[t, current]
            sequence.append(last)
            current = last

        sequence.reverse()
        return sequence









class CRFTagger(object):
    def __init__(self, n=0):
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
        lbls = labels
        lbls = labels

        transition_functions = [lambda yp, y, x_v, i, _yp=_yp, _y=_y: 1 if yp == _yp and y == _y else 0 for _yp in
                                lbls[: -1] for _y in lbls[1:]]

        def set_membership(tag):
            def fun(yp, y, x_v, i):
                if i < len(x_v) and x_v[i].lower() in word_sets[tag]:
                    return 1
                return 0

            return fun

        observation_functions = [set_membership(t) for t in word_sets]

        '''
        misc_functions = [lambda yp, y, x_v, i: 1 if i < len(x_v) and re.match('^[^0-9a-zA-Z]+$', x_v[i]) else 0,
                          lambda yp, y, x_v, i: 1 if i < len(x_v) and re.match('^[A-Z\.]+$', x_v[i]) else 0,
                          lambda yp, y, x_v, i: 1 if i < len(x_v) and re.match('^[0-9\.]+$', x_v[i]) else 0]
        '''


        tagval_functions = [
            lambda yp, y, x_v, i, _y=_y, _x=_x: 1 if i < len(x_v) and y == _y and x_v[i].lower() == _x else 0 for _y in
            labels for _x in obsrvs]

        self.model = CRF(labels=labels,
                         feature_functions=transition_functions + tagval_functions + observation_functions, word_data=word_data, label_data=label_data)
        #vectorised_x_vecs, vectorised_y_vecs = self.model.create_vector_list(word_data, label_data)
        #l = lambda theta: self.model.neg_likelihood_and_deriv(vectorised_x_vecs, vectorised_y_vecs, theta)

        #raw_input()

        #print 'Minimizing'
        def print_value(theta):
            #print self.model.neg_likelihood_and_deriv(vectorised_x_vecs, vectorised_y_vecs, theta)
            pass

        #val = optimize.fmin_l_bfgs_b(l, self.model.theta, callback=print_value)
        #theta, _, _ = val
        #self.model.theta = theta

    def predict_str_labels(self, _str, words=False):


        _str = codecs.decode(_str, 'utf-8')
        frs, _list = extract_str_features(_str, n=self.n)
        print 'symbols:' ,_list

        return self.model.predict(_list)

        #print self.model.predict(['est', 'to_', 'is_', 'thi', 'is_', 'a', '_th', 'est', 'to_'])

    def predict_collection_labels(self, collection_path):
        for folder_name in dircache.listdir(collection_path):
            if 'UE' in folder_name and os.path.isdir(collection_path + os.sep + folder_name):
                print 'on', folder_name
                if not os.path.exists(self.RESULT_DIR + os.sep + folder_name):
                    os.mkdir(self.RESULT_DIR + os.sep + folder_name)

                    for file_name in dircache.listdir(collection_path + os.sep + folder_name):
                        print ' on', file_name
                        with codecs.open(collection_path + os.sep + folder_name + os.sep + file_name, 'r', 'utf-8') as input_file:
                            with codecs.open(self.RESULT_DIR + os.sep + folder_name + os.sep + file_name, 'a', 'utf-8') as output_file:
                                _str = input_file.read()
                                sentences = sentences_tokenizer.tokenize(_str)
                                for sentence in sentences:
                                    #print 'sentence:', sentence
                                    #raw_input()
                                    frs, _list = extract_str_features(sentence, n=self.n)
                                    if not len(_list):
                                        continue
                                    tags = self.model.predict(_list)
                                    for tag in tags:
                                        output_file.write(tag + ' ')

def main():
    crf_tagger = CRFTagger()
    #print crf_tagger.predict_str_labels('i do not have money', True)
    #raw_input()
    #print crf_tagger.predict_str_labels('esto es una prueba', True)
    #raw_input()
    #print crf_tagger.predict_str_labels('yusifin yuxusu yqubun', True)

    crf_tagger.predict_collection_labels('..' + os.sep + 'data' + os.sep + 'CRF-INPUT')


if __name__ == '__main__':
    main()

