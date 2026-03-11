import matplotlib
import matplotlib.pyplot as plt
from nltk import word_tokenize
import unicodedata
matplotlib.use('Qt5Agg')
from PIL import Image, ImageFilter
import os
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import wordnet
from nltk.tokenize import sent_tokenize

#pb3 pct 1
file_path = 'data/texts.txt'
try:
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()

    propozitii = sent_tokenize(text)
    numar_propozitii = len(propozitii)

    print(f"Numărul total de propoziții identificate: {numar_propozitii}")

    for i, prop in enumerate(propozitii, 1):
        print(f"{i}. {prop}")
    print('\n')
except FileNotFoundError:
    print(f"Eroare: Fișierul {file_path} nu a fost găsit.")


#pb3 pct 2
try:
    with open(file_path, 'r', encoding='utf-8') as file:
        text = file.read()

    cuvinte = word_tokenize(text)
    doar_cuvinte = [cuvant for cuvant in cuvinte if cuvant.isalnum()]

    numar_cuvinte_reale = len(doar_cuvinte)

    print(f"Număr de cuvinte: {numar_cuvinte_reale}")
except NameError:
    print("Eroare: Variabila 'text' nu este definită. Asigură-te că ai citit fișierul mai întâi.")

#pb3 pct 3
try:
        tokeni = word_tokenize(text.lower())

        cuvinte = [t for t in tokeni if t.isalnum()]

        cuvinte_unice = set(cuvinte)
        numar_cuvinte_diferite = len(cuvinte_unice)

        print(f"Număr de cuvinte diferite (unice): {numar_cuvinte_diferite}")

except NameError:
    print("Eroare: Asigură-te că variabila 'text' este încărcată cu datele din 'data/texts.txt'.")

#pb3 pct 4
try:
        tokeni = word_tokenize(text)
        cuvinte = [t for t in tokeni if t.isalnum()]

        cuvinte_unice = list(set(cuvinte))

        if cuvinte_unice:
            lungime_max = max(len(c) for c in cuvinte_unice)
            lungime_min = min(len(c) for c in cuvinte_unice)

            cele_mai_lungi = [c for c in cuvinte_unice if len(c) == lungime_max]
            cele_mai_scurte = [c for c in cuvinte_unice if len(c) == lungime_min]

            print(f"Cel mai lung cuvânt ({lungime_max} caractere): {cele_mai_lungi}")
            print(f"Cel mai scurt cuvânt ({lungime_min} caractere): {cele_mai_scurte}")
        else:
            print("Textul nu conține cuvinte valide.")

except NameError:
    print("Eroare: Variabila 'text' nu este definită.")

# pb3 pct 5
def elimina_diacritice(text_intrare):
        text_normalizat = unicodedata.normalize('NFKD', text_intrare)

        text_fara_diacritice = "".join([c for c in text_normalizat if not unicodedata.combining(c)])

        corectii = {
            'ș': 's', 'Ș': 'S',
            'ț': 't', 'Ț': 'T'
        }
        for special, simplu in corectii.items():
            text_fara_diacritice = text_fara_diacritice.replace(special, simplu)

        return text_fara_diacritice

text_fara_diacritice = elimina_diacritice(text)
print("\nText fără diacritice:\n", text_fara_diacritice)


#pb3 pct 6
def gaseste_sinonime(cuvant):
    sinonime = set()
    for syn in wordnet.synsets(cuvant):
        for l in syn.lemmas():
            sinonime.add(l.name())
    return list(sinonime)

cuvant_ales = cele_mai_lungi[-1]
rezultat_sinonime = gaseste_sinonime(cuvant_ales)

if not rezultat_sinonime:
    print(f"\nNu s-au găsit sinonime pentru '{cuvant_ales}'.")
else:
    print(f"\nSinonime pentru cuvântul '{cuvant_ales}': {rezultat_sinonime}")