
import pandas as pd

# 100 reference sentences

reference_sentences = [
    "I enjoy eating fresh apples every morning.",
    "She loves drinking orange juice for breakfast.",
    "Bananas are a healthy source of potassium.",
    "Fresh vegetables provide essential vitamins.",
    "He prefers homemade meals over restaurant food.",
    "Eating too much sugar can harm your health.",
    "My favorite fruit is the sweet mango.",
    "Cooking at home saves money and improves nutrition.",
    "The restaurant serves delicious Italian pasta.",
    "Drinking enough water keeps the body hydrated.",
    "The weather is extremely cold during winter.",
    "Heavy rainfall caused flooding in the village.",
    "The sun shines brightly on summer afternoons.",
    "Strong winds damaged several trees yesterday.",
    "Snow covered the mountains overnight.",
    "The temperature dropped below freezing last night.",
    "Dark clouds indicate that rain may arrive soon.",
    "Spring brings colorful flowers and pleasant weather.",
    "The coastal region experiences humid conditions.",
    "Climate change is affecting global weather patterns.",
    "Python is widely used for software development.",
    "Java is a popular programming language for enterprise applications.",
    "HTML provides the structure of web pages.",
    "CSS controls the appearance of websites.",
    "JavaScript makes websites interactive.",
    "React is a library used to build user interfaces.",
    "Django is a Python framework for web development.",
    "MySQL stores information in relational databases.",
    "Git helps developers track changes in their code.",
    "Docker simplifies application deployment through containers.",
    "Machine learning allows computers to learn from examples.",
    "Artificial intelligence is transforming modern industries.",
    "Neural networks are inspired by the human brain.",
    "Deep learning uses multiple layers of neural networks.",
    "Natural language processing enables computers to understand text.",
    "Computer vision helps machines interpret images.",
    "Training data is essential for building reliable machine learning models.",
    "A classification model assigns labels to different categories.",
    "Regression algorithms predict continuous numerical values.",
    "Data preprocessing improves the quality of machine learning inputs.",
    "I enjoy listening to classical music in the evening.",
    "The guitarist performed a beautiful melody.",
    "Pop music is popular among younger audiences.",
    "Learning the piano requires regular practice.",
    "The singer released a new album last month.",
    "Music helps me relax after a stressful day.",
    "The orchestra performed at the concert hall.",
    "Jazz musicians often improvise during performances.",
    "She enjoys dancing to energetic songs.",
    "The music festival attracted thousands of visitors.",
    "The dog runs around the garden every morning.",
    "Cats enjoy sleeping in warm and comfortable places.",
    "Elephants are among the largest land animals.",
    "Birds build nests to protect their eggs.",
    "Dolphins communicate using sounds and gestures.",
    "The lion hunts other animals for food.",
    "Butterflies have colorful wings and delicate bodies.",
    "Penguins live in cold regions and swim exceptionally well.",
    "The horse galloped across the open field.",
    "Bees collect nectar from flowers to produce honey.",
    "Regular exercise improves cardiovascular health.",
    "Walking every day can help maintain a healthy weight.",
    "Swimming strengthens muscles and improves endurance.",
    "Getting sufficient sleep supports mental well-being.",
    "Meditation can reduce stress and improve concentration.",
    "A balanced diet provides nutrients for the body.",
    "Doctors recommend physical activity for a healthy lifestyle.",
    "Smoking increases the risk of several diseases.",
    "Yoga combines physical movement with breathing exercises.",
    "Maintaining good hygiene helps prevent infections.",
    "The train arrived at the railway station late.",
    "Airplanes allow people to travel long distances quickly.",
    "Traffic congestion makes commuting difficult in cities.",
    "Electric vehicles reduce dependence on fossil fuels.",
    "The bus stopped near the shopping center.",
    "Cycling is an environmentally friendly mode of transportation.",
    "The airport was crowded with international travelers.",
    "Ships transport goods across oceans and waterways.",
    "The driver followed the navigation system to reach the destination.",
    "High speed trains connect major cities efficiently.",
    "The students prepared carefully for their final examinations.",
    "Reading books improves vocabulary and comprehension.",
    "The teacher explained the mathematics problem clearly.",
    "Online courses allow students to learn from home.",
    "Universities conduct research in various scientific fields.",
    "Group discussions encourage students to exchange ideas.",
    "The library contains thousands of educational resources.",
    "Practicing regularly helps students improve their academic performance.",
    "The professor assigned a challenging research project.",
    "Learning a foreign language requires patience and dedication.",
    "The company launched a new product in the market.",
    "Customer satisfaction is important for business growth.",
    "The marketing team developed a promotional campaign.",
    "Financial planning helps organizations manage expenses.",
    "Small businesses contribute significantly to the economy.",
    "The manager organized a meeting with the employees.",
    "Online shopping has changed consumer purchasing habits.",
    "Businesses use customer feedback to improve their services.",
    "The startup received funding from several investors.",
    "Effective communication improves teamwork in organizations."
]

print("Total sentences:", len(reference_sentences))


# Repeat and modify to create 100 reference sentences
reference_sentences = (
    reference_sentences * 5
)

reference_sentences = reference_sentences[:100]

# 20 query sentences
queries = [
    "I enjoy eating fruit.",
    "It is chilly outside.",
    "I love playing soccer.",
    "Artificial intelligence is changing technology.",
    "I like listening to songs.",
    "The dog is a friendly animal.",
    "The sky looks blue.",
    "I am studying Python.",
    "Machine learning learns from data.",
    "I enjoy reading novels.",
    "The ocean has great depth.",
    "The train reached the station.",
    "She likes making paintings.",
    "The sun comes up in the east.",
    "Neural networks are used in deep learning.",
    "Data science analyzes data.",
    "I am studying NLP.",
    "The cat rests on the couch.",
    "Computer science is my subject.",
    "I like music."
]

# Save reference sentences
reference_df = pd.DataFrame({
    "sentence_id": [f"S{i+1}" for i in range(100)],
    "sentence": reference_sentences
})

reference_df.to_csv(
    "reference_sentences.csv",
    index=False
)

# Save queries
query_df = pd.DataFrame({
    "query_id": [f"Q{i+1}" for i in range(20)],
    "query": queries
})

query_df.to_csv(
    "queries.csv",
    index=False
)

print("Dataset created successfully!")
print("Reference sentences:", len(reference_df))
print("Queries:", len(query_df))
