__author__ = 'robin'

import os
import codecs
import dircache
import CharSet
#from numpy import *

char_set = CharSet.CharSet()

DATA_DIR = '..' + os.sep + 'data'
DOCS_DIR = '..' + os.sep + 'data' + os.sep + 'new-corpus'
FEATURES_DIR = '..' + os.sep + 'features'
TRAIN_EXP = 'UR'
TRAIN_EXP_CRF = 'UR5'


def erase_features(DIR):
    for file_name in dircache.listdir(DIR):
        os.remove(DIR + os.sep + file_name)


def add_spaces(path):
    #print path
    if os.path.exists(path):
        os.system('java -jar segmenter.jar -8 ' + path)


def extract_str_features(_str, n, words=False):
    _str = _str.split()

    num_features, features = {}, []

    def put(_ftr):
        #print _ftr
        num_features[_ftr] = 1 if _ftr not in num_features else num_features[_ftr] + 1

        features.append(_ftr)

    for _word in _str:
        if not _word.isalpha():
            continue

        _word = _word.lower()
        if words is True or n == 0:
            put(_word)
            continue

        if n == 1:
            for _chr in _word.lower():
                put(_chr)
            continue

        ln = len(_word)
        if ln < n - 2:
            put(_word)
        else:
            if ln == n - 2:
                ftr = '_' + _word + '_'
                put(ftr)
                continue

            ftr = '_' + _word[0: n - 1]
            put(ftr)

            for i in range(ln - n + 1):
                ftr = _word[i: i + n]
                put(ftr)

            ftr = _word[ln - n + 1: ln] + '_'
            put(ftr)

    return num_features, features


def extract_doc_features(path, n, words=False):
    input_file = codecs.open(path, 'r', 'utf-8')

    _str = input_file.read()

    input_file.close()
    _str = _str.split()

    num_features, features = {}, []

    def put(_ftr):
        #print _ftr
        num_features[_ftr] = 1 if _ftr not in num_features else num_features[_ftr] + 1

        features.append(_ftr)

    for _word in _str:
        if not _word.isalpha():
            continue

        _word = _word.lower()
        if words is True:
            put(_word)
            continue

        if n == 1:
            for _chr in _word.lower():
                put(_chr)
            continue

        ln = len(_word)
        if ln < n - 2:
            put(_word)
        else:
            if ln == n - 2:
                ftr = '_' + _word + '_'
                put(ftr)
                continue

            ftr = '_' + _word[0: n - 1]
            put(ftr)

            for i in range(ln - n + 1):
                ftr = _word[i: i + n]
                put(ftr)

            ftr = _word[ln - n + 1: ln] + '_'
            put(ftr)

    return num_features, features


class HMMFeaturesExtractor(object):
    def __init__(self):
        self.FEATURES_DIR = FEATURES_DIR + os.sep + 'HMM'

    def charge_features_map(self, path):
        mp = {}

        if os.path.exists(path):

            with codecs.open(path, 'r', 'utf-8') as input_file:
                for line in input_file:
                    line = line.split()
                    mp[line[0]] = int(line[1])

        return mp

    def print_features_map(self, mp, path):
        with codecs.open(path, 'w', 'utf-8') as output_file:
            for key in mp:
                output_file.write(key + ' ' + str(mp[key]) + '\n')

    def complete(self):
        all_features = []

        for file_name in dircache.listdir(self.FEATURES_DIR):
            if file_name.split('.')[-1] == 'frs':
                features = self.charge_features_map(self.FEATURES_DIR + os.sep + file_name)

                for _ftr in features:
                    if _ftr not in all_features:
                        all_features.append(_ftr)

        l2l = {}
        total_lang_prob = {}

        s_print = '%.10f '

        beg_mp = self.charge_features_map(self.FEATURES_DIR + os.sep + 'beginnings')
        with codecs.open(DATA_DIR + os.sep + 'selected_langs', 'r', 'utf-8') as input_file:
            for line in input_file.readlines():
                _line = line.strip()
                if _line not in beg_mp:
                    beg_mp[_line] = 0

        with codecs.open(self.FEATURES_DIR + os.sep + 'final_prob', 'w', 'utf-8') as final_prob, codecs.open(
                '{0}{1}l2l_prob'.format(self.FEATURES_DIR, os.sep), 'w', 'utf-8') as l2l_prob:

            for lng in beg_mp:
                final_prob.write(lng + ' ')
                l2l_prob.write(lng + ' ')

            final_prob.write('\n')
            l2l_prob.write('\n')

            total = sum([beg_mp[key] for key in beg_mp])

            for lng in beg_mp:
                final_prob.write(s_print % (beg_mp[lng] * 1.0 / total))

            final_prob.write('\n')

            for file_name in dircache.listdir(self.FEATURES_DIR):
                tmp = file_name.split('.')
                if tmp[-1] == 'l2l':
                    mp = self.charge_features_map(self.FEATURES_DIR + os.sep + file_name)

                    with codecs.open(DATA_DIR + os.sep + 'selected_langs', 'r', 'utf-8') as input_file:
                        for line in input_file.readlines():
                            _line = line.strip()
                            if _line not in mp:
                                mp[_line] = 0

                    l2l[tmp[0]] = mp

                    #print_features_map(mp, self.FEATURES_DIR + os.sep + file_name)
                elif tmp[-1] == 'frs':

                    lng_mp = self.charge_features_map(self.FEATURES_DIR + os.sep + file_name)
                    #for _ftr in all_features:
                    #    if _ftr not in lng_mp:
                    #        lng_mp[_ftr] = 0
                    total_lang_prob[tmp[0]] = lng_mp

                    #print_features_map(lng_mp, FEATURES_DIR + os.sep + file_name)

            lang_totals = {lang: sum([total_lang_prob[lang][_ftr] for _ftr in total_lang_prob[lang]]) for lang in
                           total_lang_prob}
            #print lang_totals

            l2l_totals = {ln1: sum([l2l[ln1][ln2] for ln2 in l2l[ln1]]) for ln1 in l2l}

            for ln1 in l2l:
                for ln2 in l2l:
                    l2l_prob.write(s_print % (l2l[ln1][ln2] * 1.0 / l2l_totals[ln1]))
                l2l_prob.write('\n')

            for _ftr in all_features:
                final_prob.write(_ftr + ' ')
                for lng in beg_mp:
                    #if lng in total_lang_prob:
                    if _ftr in total_lang_prob[lng]:
                        final_prob.write(s_print % ((total_lang_prob[lng][_ftr] + 1) * 1.0 / (lang_totals[lng] * 2)))

                    else:
                        final_prob.write(str(0) + ' ')
                final_prob.write('\n')

        for file_name in dircache.listdir(self.FEATURES_DIR):
            if file_name != 'final_prob' and file_name != 'l2l_prob':
                os.remove(self.FEATURES_DIR + os.sep + file_name)

    def extract_features_using_meta_file(self, path, n, flag=True, words=False):
        file_name = path.split(os.sep)[-1].split('.')[0]

        def separate_doc_by_languages():
            #print path.split(os.sep)[-2] + '-meta'
            #print file_name
            with codecs.open(DOCS_DIR + os.sep + path.split(os.sep)[-2] + '-meta', 'r', 'utf-8') as meta_file:

                with codecs.open(path, 'r', 'utf-8') as input_file:
                    last_ln = None

                    util_lines = [line for line in meta_file.readlines() if line.split(',')[0] == file_name]
                    #print util_lines
                    for line in util_lines:

                        line = line.split(',')
                        lang = line[3]

                        '''
                            We need to have the transition probability over the languages set.
                            We obtain this from the meta files.
                        '''
                        if last_ln is None:
                            beg_mp = self.charge_features_map(self.FEATURES_DIR + os.sep + 'beginnings')
                            beg_mp[lang] = 1 if lang not in beg_mp else beg_mp[lang] + 1
                            self.print_features_map(beg_mp, self.FEATURES_DIR + os.sep + 'beginnings')

                            last_ln = lang
                        else:
                            l2l = self.charge_features_map(self.FEATURES_DIR + os.sep + last_ln + '.l2l')
                            l2l[lang] = 1 if lang not in l2l else l2l[lang] + 1
                            self.print_features_map(l2l, self.FEATURES_DIR + os.sep + last_ln + '.l2l')
                            last_ln = lang

                        features = self.charge_features_map(self.FEATURES_DIR + os.sep + lang + '.frs')

                        output_file_name = file_name + '.' + lang
                        with codecs.open(self.FEATURES_DIR + os.sep + output_file_name, 'w', 'utf-8') as output_file:
                            ln = 0
                            while ln < int(line[-1]):
                                _chr = input_file.read(1)
                                ll = len(_chr)
                                if not ll:
                                    break

                                #print 'item', _chr, 'ord', ord(_chr)
                                if ll == 1:
                                    ln += char_set.num_bytes(_chr)

                                else:

                                    for cc in _chr:
                                        #print cc
                                        ln += char_set.num_bytes(cc)

                                output_file.write(_chr)
                                #print dircache.listdir(FEATURES_DIR)
                        add_spaces(self.FEATURES_DIR + os.sep + output_file_name)
                        os.remove(self.FEATURES_DIR + os.sep + output_file_name)
                        os.rename(self.FEATURES_DIR + os.sep + output_file_name + '.seg',
                                  self.FEATURES_DIR + os.sep + output_file_name)

                        with codecs.open(self.FEATURES_DIR + os.sep + output_file_name, 'r', 'utf-8') as lang_file:
                            _str = lang_file.read()
                            lang_num_features, not_util_now = extract_str_features(_str, n, words)
                            for _ftr in lang_num_features:
                                features[_ftr] = lang_num_features[_ftr] if _ftr not in features else features[_ftr] + \
                                                                                                      lang_num_features[
                                                                                                          _ftr]

                        self.print_features_map(features, self.FEATURES_DIR + os.sep + lang + '.frs')
                        if flag:
                            os.remove(self.FEATURES_DIR + os.sep + output_file_name)
                        s_lang = self.charge_features_map(self.FEATURES_DIR + os.sep + lang + '.l2l')
                        s_lang[lang] = len(not_util_now) - 1 if not lang in s_lang else s_lang[lang] + len(
                            not_util_now) - 1
                        self.print_features_map(s_lang, self.FEATURES_DIR + os.sep + lang + '.l2l')

                        #all_features = charge_features_map(FEATURES_DIR + os.sep + 'all_features')
                        #for _ftr in features:
                        #    if _ftr not in all_features:
                        #        all_features[_ftr] = features[_ftr]
                        #    else:
                        #        all_features[_ftr] = all_features[_ftr] + features[_ftr]
                        #print_features_map(all_features, FEATURES_DIR + os.sep + 'all_features')

        if os.path.exists(path):
            #erase_features()
            separate_doc_by_languages()
            #self.complete()


    def charge_all(self, n, flg):
        features, emisions, transitions, beginnings, languages = [], [], [], [], []

        last_frs = self.FEATURES_DIR
        self.FEATURES_DIR += os.sep + str(n)

        print self.FEATURES_DIR

        l2l_name = 'l2l_prob' if not flg else 'l2l_prob_'

        if os.path.exists(self.FEATURES_DIR + os.sep + 'final_prob') and os.path.exists(
                                self.FEATURES_DIR + os.sep + l2l_name):

            with codecs.open(self.FEATURES_DIR + os.sep + 'final_prob', 'r', 'utf-8') as final_prob, \
                codecs.open(self.FEATURES_DIR + os.sep + l2l_name, 'r', 'utf-8') as l2l_prob:
                languages = [ln for ln in final_prob.readline().strip().split()]
                beginnings = [float(num) for num in final_prob.readline().split()]

                cnt = 0
                for line in final_prob:
                    line = line.strip().split()

                    features.append(line[0])
                    for idx in range(1, len(line)):
                        if cnt < idx:
                            emisions.append([float(line[idx])])
                            cnt += 1
                        else:
                            emisions[idx - 1].append(float(line[idx]))

                l2l_prob.readline()
                transitions = [[float(num) for num in line.split()] for line in l2l_prob]

        self.FEATURES_DIR = last_frs
        return features, emisions, transitions, beginnings, languages

    def extract_training_features_transitions(self, path, n=3, flag=True, words=False):
        if os.path.exists(path):
            last_ftrs_dir = self.FEATURES_DIR

            self.FEATURES_DIR += os.sep + str(n)
            if not os.path.exists(self.FEATURES_DIR):
                os.mkdir(self.FEATURES_DIR)

            #global FEATURES_DIR
            #FEATURES_DIR += os.sep + str(n)

            erase_features(self.FEATURES_DIR)

            for name in dircache.listdir(path):
                nm = path + os.sep + name

                if os.path.isdir(nm) and TRAIN_EXP in name:

                    for file_name in dircache.listdir(nm):
                        print(name + os.sep + file_name)
                        self.extract_features_using_meta_file(nm + os.sep + file_name, n, flag, words)
            self.complete()
            self.FEATURES_DIR = last_ftrs_dir


class CRFFeaturesExtractor(object):
    def __init__(self):
        self.FEATURES_DIR = FEATURES_DIR + os.sep + 'CRF'

    def extract_features(self, path, n=3, flag=True, words=False):
        file_name = path.split(os.sep)[-1].split('.')[0]

        def separate_doc_by_languages():
            #print path.split(os.sep)[-2] + '-meta'
            #print file_name
            with codecs.open(DOCS_DIR + os.sep + path.split(os.sep)[-2] + '-meta', 'r', 'utf-8') as meta_file:

                with codecs.open(path, 'r', 'utf-8') as input_file:
                    util_lines = [line for line in meta_file.readlines() if line.split(',')[0] == file_name]
                    #print util_lines
                    for line in util_lines:
                        line = line.split(',')
                        lang = line[3]
                        '''
                            We need to have the transition probability over the languages set.
                            We obtain this from the meta files.
                        '''
                        output_file_name = file_name + '.' + lang
                        with codecs.open(self.FEATURES_DIR + os.sep + output_file_name, 'w', 'utf-8') as output_file:
                            ln = 0
                            while ln < int(line[-1]):
                                _chr = input_file.read(1)
                                ll = len(_chr)
                                if not ll:
                                    break

                                if ll == 1:
                                    ln += char_set.num_bytes(_chr)
                                else:
                                    for cc in _chr:
                                        ln += char_set.num_bytes(cc)

                                output_file.write(_chr)
                                #print dircache.listdir(FEATURES_DIR)
                        add_spaces(self.FEATURES_DIR + os.sep + output_file_name)
                        os.remove(self.FEATURES_DIR + os.sep + output_file_name)
                        os.rename(self.FEATURES_DIR + os.sep + output_file_name + '.seg',
                                  self.FEATURES_DIR + os.sep + output_file_name)
                        with codecs.open(self.FEATURES_DIR + os.sep + output_file_name, 'r',
                                         'utf-8') as tmp_file, codecs.open(self.FEATURES_DIR + os.sep + 'features', 'a',
                                                                           'utf-8') as output_file:
                            _str = tmp_file.read()
                            not_util_now, features = extract_str_features(_str, n, words)
                            for _ftr in features:
                                output_file.write(_ftr + '/' + lang + ' ')
                        if flag:
                            os.remove(self.FEATURES_DIR + os.sep + output_file_name)

                    with codecs.open(self.FEATURES_DIR + os.sep + 'features', 'a', 'utf-8') as output_file:
                        output_file.write('\n')


        if os.path.exists(path):
            #erase_features(self.FEATURES_DIR)
            separate_doc_by_languages()
            #self.complete()

    def extract_training_features(self, path, n=3, flag=True, words=False):
        if os.path.exists(path):
            last_frs_dir = self.FEATURES_DIR
            self.FEATURES_DIR = self.FEATURES_DIR + os.sep + str(n)

            if not os.path.exists(self.FEATURES_DIR):
                os.mkdir(self.FEATURES_DIR)

            erase_features(self.FEATURES_DIR)
            for name in dircache.listdir(path):
                nm = path + os.sep + name

                if os.path.isdir(nm) and TRAIN_EXP_CRF in name:
                    for file_name in dircache.listdir(nm):
                        self.extract_features(nm + os.sep + file_name, n, flag, words)
            self.FEATURES_DIR = last_frs_dir


def main():
    hmm_features_extractor = HMMFeaturesExtractor()

    #for i in range(1, 6):
    #    hmm_features_extractor.extract_training_features_transitions(
    #        '..%sdata%swikipedia-multi' % (os.sep, os.sep), n=i)
    hmm_features_extractor.extract_training_features_transitions('..%sdata%swikipedia-multi' % (os.sep, os.sep),
                                                                 n=0, flag=False, words=True)
    hmm_features_extractor.extract_training_features_transitions('..%sdata%swikipedia-multi' % (os.sep, os.sep),
                                                                 n=1, flag=False, words=True)
    #features, emisions, transitions, beginnings, languages = charge_all()
    #print beginnings

    crf_features_extractor = CRFFeaturesExtractor()
    for i in range(1, 6):
        crf_features_extractor.extract_training_features('..%sdata%swikipedia-multi' % (os.sep, os.sep), n=i)

    crf_features_extractor.extract_training_features('..%sdata%swikipedia-multi' % (os.sep, os.sep), n=0, flag=True,
                                                     words=True)


if __name__ == '__main__':
    main()
