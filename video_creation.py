import pandas
import random


class video:
    def __init__(self, df: pandas.DataFrame, tag_count: int = 3):
        """Creates a new video

        Args:
            df (pandas.DataFrame): The dataframe you're pulling data from. Designed to be used with pandas.read_csv()
            tag_count (int, optional): The number of tags the generated video should have. Defaults to 3.
        """
        self.length = tag_count
        self.tags = []
        self.sentiment = []

        for _ in range(tag_count):
            name, sen = self.video_creation(df)
            self.tags.append(name)
            self.sentiment.append(sen)

    def video_creation(self, df: pandas.DataFrame) -> tuple[str, float]:
        """Randomly generates a new tag for a video

        Args:
            df (pandas.DataFrame): The dataframe you're pulling data from. Designed to be used with pandas.read_csv()

        Returns:
            tuple[str, float]: Returns the new tag as a tuple of the name and the sentiment score attached to the name
        """
        index = random.randrange(len(df))
        column = df.iloc[index]
        name = column["Name"]
        sentiment = column["Sentiment"]
        return name, sentiment

    def get_tags(self, index: int = -1):
        if index == -1:
            return self.tags
        else:
            return self.tags[index]

    def get_sentiment(self, index: int = -1):
        if index == -1:
            return self.sentiment
        else:
            return self.sentiment[index]

    def size(self):
        return self.length


def main():
    df = pandas.read_csv("./Dataset/tag_sentiment_map.csv")
    vid = video(df, tag_count=3)

    print(f"{vid.get_tags()}")
    print(f"{vid.get_sentiment()}")

    for i in range(vid.size()):
        print(f"{vid.get_tags(i)} : {vid.get_sentiment(i)}")

    return 0


if __name__ == "__main__":
    main()
