
import argparse
import pickle
import json
from pathlib import Path



# def clean(text):
#     # Same cleaning as IMDB; Yelp also has literal "\n" escapes
#     text = text.replace("\\n", " ")
#     return " ".join(re.sub(r"</?(br|i|em|hr)\s*/?>", " ", text).split())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="part3/data/paraphrases/DipperParaphraser/0")
    # ap.add_argument("--n", type=int, default=2000, help="total reviews, split evenly by class")
    # ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    src = Path(a.src)
    with open(src / "paraphrases.json") as file:
        records = json.load(file)

    og = [(x["sentence"], x["label"]) for x in records]
    para = pickle.load(open(src / "paraphrases_for_generation.pkl", "rb"))

    assert len(og) == len(para), f"{len(og)} vs {len(para)}"
    for i, ((_, label_o), (_, label_p)) in enumerate(zip(og, para)):
        assert label_o == label_p, f"label mismatch {i} : {label_o} vs {label_p}"

    # ds = load_dataset("fancyzhx/yelp_polarity", split="test")
    # rng = random.Random(a.seed)
    # og = []
    # for label in (0, 1):
    #     idx = [i for i, l in enumerate(ds["label"]) if l == label]
    #     og += [(clean(ds[i]["text"]), label) for i in rng.sample(idx, a.n // 2)]
    # rng.shuffle(og)

    # path = Path(a.og)
    # path.mkdir(parents=True, exist_ok=True)
    pickle.dump(og, open(src / "originals_for_generation.pkl", "wb"))
    lens = sorted(len(t.split()) for t, _ in og)
    print(f"{len(og)} ogs, {sum(l for _, l in og)} positive, "
          f"median {lens[len(lens) // 2]} words, max {lens[-1]}")
