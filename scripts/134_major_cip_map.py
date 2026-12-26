# -*- coding: utf-8 -*-
"""134: map the 320 most common reported majors (97% of persons with a major) to the
US Dept of Education CIP 2-digit family, plus a STEM flag following the DHS STEM Designated
Degree Program list (whole families 11, 14, 15, 26, 27, 40, 41 + listed programmes in other
families). Majors outside the top 320 are left unmapped ('other'). Hand-assigned; the table
is published in the SI.
Outputs: docs/major_to_cip.csv, docs/major_to_cip_summary.csv"""
import io
import pandas as pd

FAM = {
    '01': 'Agriculture & animal/plant sciences', '03': 'Natural resources & conservation',
    '04': 'Architecture & planning', '05': 'Area, ethnic & cultural studies',
    '09': 'Communication & journalism', '10': 'Communications technologies',
    '11': 'Computer & information sciences', '12': 'Culinary & personal services',
    '13': 'Education', '14': 'Engineering', '15': 'Engineering technologies',
    '16': 'Foreign languages & linguistics', '19': 'Family & consumer sciences',
    '22': 'Legal professions', '23': 'English language & literature',
    '24': 'Liberal arts & general studies', '26': 'Biological & biomedical sciences',
    '27': 'Mathematics & statistics', '30': 'Multi/interdisciplinary studies',
    '31': 'Parks, recreation & kinesiology', '38': 'Philosophy & religious studies',
    '39': 'Theology & religious vocations', '40': 'Physical sciences',
    '42': 'Psychology', '43': 'Homeland security & law enforcement',
    '44': 'Public administration & social service', '45': 'Social sciences',
    '46': 'Construction trades', '47': 'Mechanic & repair technologies',
    '48': 'Precision production', '49': 'Transportation', '50': 'Visual & performing arts',
    '51': 'Health professions', '52': 'Business & management', '54': 'History',
}
STEM_FAMILIES = {'11', '14', '15', '26', '27', '40', '41'}
# programmes outside the STEM families that are on the DHS list (6-digit CIP in note)
STEM_LISTED = {'data science': '30.7001', 'environmental science': '03.0104', 'environmental studies': '03.0103',
               'food science': '01.1001', 'animal science': '01.0901', 'agronomy': '01.1102',
               'agricultural economics': '01.0103', 'actuarial science': '52.1304', 'management science': '52.1301',
               'forensics': '43.0106', 'forensic science': '43.0106', 'cognitive science': '30.2501',
               'forestry': '03.0501', 'sustainability': '30.3301'}

# major -> (cip2, note)   ambiguous assignments carry a note
M = {}
def a(cip, *majors, note=''):
    for m in majors:
        M[m] = (cip, note)

a('52', 'management', 'business administration', 'business', 'marketing', 'finance', 'accounting',
  'business administration and management', 'business management', 'commerce', 'leadership',
  'international business', 'project management', 'human resources management', 'advertising' if False else 'hospitality',
  'supply chain management', 'logistics', 'entrepreneurship', 'real estate', 'human resources', 'tourism',
  'accountancy', 'banking', 'financial management', 'organizational leadership', 'human resource management',
  'business studies', 'operations management', 'business marketing', 'corporate finance', 'hospitality management',
  'business economics', 'entrepreneurial studies', 'organizational management', 'retail', 'hotel management',
  'travel services management', 'business finance', 'tourism management', 'management studies', 'consulting',
  'general business', 'international finance', 'business admin', 'finance and marketing', 'industrial relations',
  'financial accounting', 'hospitality and tourism', 'event planning', 'construction management',
  'information systems management', 'actuarial science', 'management science')
a('42', 'psychology', 'counseling psychology', 'clinical psychology', 'industrial and organizational psychology',
  'applied psychology', 'social psychology', 'educational psychology')
a('13', 'education', 'teaching', 'elementary education', 'special education', 'early childhood education',
  'teacher education', 'physical education', 'general education', 'curriculum and instruction', 'music education',
  'health education', 'counseling', note='')
M['counseling'] = ('13', 'counselor education 13.11; could be 51.15 mental-health counseling')
a('45', 'economics', 'political science', 'sociology', 'government', 'political science and government',
  'international relations', 'anthropology', 'geography', 'social sciences', 'politics', 'criminology',
  'social science', 'international economics', 'international affairs', 'international development',
  'applied economics', 'urban studies')
M['international studies'] = ('45', 'could be 30.2001 international/global studies')
M['social studies'] = ('45', 'could be 13.1318 social studies teacher education')
a('09', 'communication', 'communications', 'journalism', 'media studies', 'public relations', 'advertising',
  'communication studies', 'television', 'broadcast journalism', 'broadcasting', 'publishing')
M['media management'] = ('09', 'could be 52 business')
a('51', 'nursing', 'medicine', 'pharmacy', 'health care administration', 'public health', 'physical therapy',
  'health services', 'healthcare', 'occupational therapy', 'health science', 'speech language pathology',
  'dentistry', 'health care', 'healthcare administration', 'family therapy', 'health administration',
  'nursing administration', 'dental hygiene', 'medical insurance', 'global health', 'radiology', 'audiology',
  'health promotion')
M['nutrition'] = ('51', 'dietetics 51.31; could be 30.19 nutrition sciences')
M['occupational safety'] = ('51', 'occupational health 51.22; could be 15.07')
a('22', 'law', 'paralegal', 'legal studies', 'international law', 'paralegal studies', 'pre law')
M['business law'] = ('22', 'could be 52')
a('14', 'engineering', 'mechanical engineering', 'electronics engineering', 'civil engineering', 'computer engineering',
  'electrical engineering', 'software engineering', 'chemical engineering', 'industrial engineering',
  'biomedical engineering', 'robotics', 'environmental engineering', 'mechatronics', 'aerospace engineering',
  'medical engineering', 'petroleum engineering', 'bioengineering', 'computer science and engineering',
  'architectural engineering', 'nuclear engineering')
M['mining'] = ('14', 'mining engineering 14.21')
a('15', 'electronics', note='')
M['electronics'] = ('15', 'electrical/electronics engineering technology 15.03')
M['telecommunications'] = ('15', 'telecommunications technology 15.0305; could be 11.09')
M['energy'] = ('15', 'energy systems technology; ambiguous')
a('11', 'computer science', 'information systems', 'computer applications', 'computer programming',
  'computer systems', 'informatics', 'information science', 'computer information systems', 'cybersecurity',
  'web development', 'computer application', 'computer and information systems', 'software development',
  'computer graphics')
M['information systems'] = ('11', 'information science 11.04; could be 52.12 MIS')
a('26', 'biology', 'biochemistry', 'biotechnology', 'molecular biology', 'microbiology', 'neuroscience',
  'physiology', 'ecology', 'zoology', 'genetics', 'epidemiology', 'pharmacology', 'immunology',
  'bioinformatics', 'botany', 'marine biology', 'anatomy')
a('27', 'mathematics', 'statistics', 'applied mathematics')
a('40', 'chemistry', 'physics', 'geology', 'materials science', 'earth science', 'organic chemistry',
  'applied physics', 'geosciences')
a('23', 'english', 'literature', 'english language', 'english language and literature', 'english literature',
  'writing', 'creative writing', 'rhetoric')
M['english language arts'] = ('23', 'could be 13.1305 English teacher education')
a('24', 'general studies', 'liberal arts', 'liberal studies', 'humanities')
a('50', 'design', 'art', 'graphic design', 'music', 'film', 'fashion', 'theatre', 'multimedia', 'photography',
  'animation', 'studio arts', 'fine arts', 'theater', 'dance', 'product design', 'apparel design',
  'visual communications', 'drama', 'illustration', 'acting', 'painting', 'fashion design', 'fine art',
  'industrial design', 'studio art', 'drawing', 'performing arts', 'interactive media', 'voice',
  'art and design', 'piano', 'art history')
M['composition'] = ('50', 'music composition 50.09; could be 23.13 English composition')
a('54', 'history', 'american history')
a('38', 'philosophy', 'religious studies', 'ethics')
a('39', 'theology', 'ministry', 'theological studies', 'biblical studies')
a('43', 'criminal justice', 'corrections', 'law enforcement', 'police science', 'homeland security',
  'forensics', 'forensic science')
a('04', 'architecture', 'regional planning', 'landscape architecture', 'urban planning')
a('44', 'social work', 'public administration', 'public policy', 'human services', 'public affairs')
a('16', 'spanish', 'french', 'german', 'spanish language', 'linguistics', 'spanish language and literature',
  'french language', 'chinese', 'german language', 'italian', 'chinese language', 'japanese', 'latin',
  'french language and literature', 'russian', 'japanese language', 'french studies', 'classics')
a('31', 'exercise science', 'kinesiology', 'coaching', 'sports management', 'sport management')
a('19', 'human development', 'child development')
a('12', 'culinary arts', 'cosmetology', 'baking')
a('30', 'data science', 'interdisciplinary studies', 'cognitive science', 'sustainability')
M['applied science'] = ('30', 'ambiguous; interdisciplinary')
M['global studies'] = ('30', 'international/global studies 30.20')
a('03', 'environmental science', 'environmental studies', 'forestry')
a('01', 'agriculture', 'food science', 'animal science', 'horticulture', 'agronomy', 'agricultural economics')
a('46', 'construction')
M['construction'] = ('46', 'construction trades; could be 15.10 / 52.20')
a('47', 'automotive mechanics')
a('48', 'welding')
a('49', 'aviation')
M['aviation'] = ('49', 'air transportation 49.01; could be 14.02 aerospace')
a('05', 'american studies', 'european studies')

top = pd.read_csv('docs/majors_top320.csv')
rows = []
for m, n in zip(top.major, top.n_persons):
    cip, note = M.get(m, ('other', 'UNMAPPED'))
    stem = int(cip in STEM_FAMILIES or m in STEM_LISTED)
    if m in STEM_LISTED:
        note = (note + '; ' if note else '') + f'DHS STEM list {STEM_LISTED[m]}'
    rows.append({'major': m, 'n_persons': n, 'cip2': cip, 'cip_family': FAM.get(cip, 'other'),
                 'stem': stem, 'note': note})
df = pd.DataFrame(rows)
df.to_csv('docs/major_to_cip.csv', index=False)
unm = df[df.cip2 == 'other']
print('unmapped:', len(unm), unm.major.tolist()[:20])
s = df.groupby(['cip2', 'cip_family'], as_index=False).agg(n_majors=('major', 'size'), n_persons=('n_persons', 'sum'))
s['share'] = (s.n_persons / s.n_persons.sum()).round(3)
s = s.sort_values('n_persons', ascending=False)
s.to_csv('docs/major_to_cip_summary.csv', index=False)
print(s.to_string(index=False))
print('\nSTEM share of persons:', round(df.loc[df.stem == 1, 'n_persons'].sum() / df.n_persons.sum(), 3))
print('majors with notes:', int((df.note != '').sum()))
