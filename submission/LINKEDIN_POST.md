🧠 Deep Learning Project Part B: RNN vs LSTM

Does an LSTM really beat a basic RNN? I tested it on 10 years of Melbourne daily minimum temperatures (3,650 days).

📊 What I found (test set):
• Both models beat the "tomorrow = today" baseline (MAE 1.81 / 1.83 vs 2.04 °C)
• With longer 30–90 day windows the LSTM is slightly better and more stable across seeds
• But it needs ~4× the parameters and up to 2× the training time, and on a short-memory task like this, the simple RNN is surprisingly competitive

🛠 Keras models, trained on the same data, split and settings. The demo runs both networks live in your browser (weights exported to JavaScript).

🔗 Live demo: <VERCEL_URL>
💻 GitHub: <GITHUB_URL>
🎥 Video walkthrough: <YOUTUBE_URL>
📄 Report: <REPORT_URL>

Thanks to our instructor for the project!

#DeepLearning #RNN #LSTM #MachineLearning #TimeSeries #Keras #Vercel #AI
