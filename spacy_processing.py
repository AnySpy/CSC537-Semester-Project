import spacy
import pandas as pd


def get_tag_score(tag_text):
    pos_anchor = nlp("excellent amazing wonderful")
    neg_anchor = nlp("terrible horrible awful")
    tag = nlp(tag_text)
    score = tag.similarity(pos_anchor) - tag.similarity(neg_anchor)
    print(f"{tag_text}: {score}")
    return score


def main():
    vocab = pd.read_csv("./Dataset/vocabulary.csv")
    vocab = vocab.dropna(subset=["Name"])
    vocab["Sentiment"] = vocab["Name"].apply(get_tag_score)
    vocab.to_csv("./Dataset/tag_sentiment_map.csv", index=False)


if __name__ == "__main__":
    nlp = spacy.load("en_core_web_md")
    main()
