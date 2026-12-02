## raw  (p01 2020-03-30)

Today's forecast for fatigue is 3, which is slightly lower than the recent level of 7. The readiness forecast is 8, which is slightly higher than the recent level of 7. The most notable measurements from last night were 473 sleep minutes and a sleep efficiency of 100. The forecast for today's fatigue is based on the recent data, and the forecast for readiness is based on the recent data as well. The forecast for sleep quality is based on the recent data, and the forecast for stress is based on the recent data. The forecast is based on the recent data, and it is likely accurate because the recent data reflects the person's current state.

Checker flags:
- ['no_citation', 'direction_mismatch']: Today's forecast for fatigue is 3, which is slightly lower than the recent level of 7.
- ['no_citation']: The readiness forecast is 8, which is slightly higher than the recent level of 7.
- ['no_citation', 'unsupported_number:473,100']: The most notable measurements from last night were 473 sleep minutes and a sleep efficiency of 100.
- ['no_citation', 'unsupported_inference']: The forecast for today's fatigue is based on the recent data, and the forecast for readiness is based on the recent data as well.
- ['no_citation', 'unsupported_inference']: The forecast for sleep quality is based on the recent data, and the forecast for stress is based on the recent data.
- ['no_citation']: The forecast is based on the recent data, and it is likely accurate because the recent data reflects the person's current state.

## prompt_only  (p01 2020-03-30)

Your fatigue forecast for this morning is 3, which is slightly fresher than your recent average of 2.8. Your readiness to train forecast is 8, which is about the same as your recent average of 7.7.

Notable measurements from last night or yesterday:
- Sleep quality: 3, which is slightly more restful than usual.
- Fitbit sleep score: 78, which is higher than usual by 5 points.
- Deep sleep: 35 minutes, which is lower than usual by 13 minutes.
- REM sleep: 70 minutes, which is higher than usual by 8 minutes.
- Sleep efficiency: 98%, which is about the same as usual.
- Resting heart rate during sleep: 53 bpm, which is higher than usual by 2 bpm.
- Steps: 6,698, which is lower than usual by 2,601 steps.
- Very active minutes: 22 minutes, which is lower than usual.

The most notable drivers for the forecast:
- Fitbit sleep score: 78, which is higher than usual by 5 points.
- Very active minutes: 22 minutes, which is lower than usual by 2,601 steps.

The forecast is typically off by 0.42 points on people the model never saw, so treat it as a rough guide.

Checker flags:
- ['no_citation', 'valence_mismatch']: Your fatigue forecast for this morning is 3, which is slightly fresher than your recent average of 2.8.
- ['no_citation']: Your readiness to train forecast is 8, which is about the same as your recent average of 7.7.
- ['no_citation', 'valence_mismatch']: Sleep quality: 3, which is slightly more restful than usual.
- ['no_citation']: Fitbit sleep score: 78, which is higher than usual by 5 points.
- ['no_citation']: Deep sleep: 35 minutes, which is lower than usual by 13 minutes.
- ['no_citation']: REM sleep: 70 minutes, which is higher than usual by 8 minutes.
- ['no_citation']: Sleep efficiency: 98%, which is about the same as usual.
- ['no_citation']: Resting heart rate during sleep: 53 bpm, which is higher than usual by 2 bpm.
- ['no_citation']: Steps: 6,698, which is lower than usual by 2,601 steps.
- ['no_citation', 'unsupported_comparison']: Very active minutes: 22 minutes, which is lower than usual.
- ['no_citation']: Fitbit sleep score: 78, which is higher than usual by 5 points.
- ['no_citation', 'unsupported_comparison']: Very active minutes: 22 minutes, which is lower than usual by 2,601 steps.
- ['no_citation']: The forecast is typically off by 0.42 points on people the model never saw, so treat it as a rough guide.

## constrained  (p01 2020-03-30)

The fatigue forecast is off by 0.42 points, as it's typically off by 0.46 points on people the model never saw. The sleep quality forecast is off by 0.42 points, as it's typically off by 0.46 points on people the model never saw. [A1, D1]
The readiness to train forecast is off by 1.00 points, as it's typically off by 1.01 points on people the model never saw. The sleep quality forecast is off by 1.00 points, as it's typically off by 1.01 points on people the model never saw. [A2, D2]
The sleep quality forecast is driven by a lower deep sleep time (35 min) compared to usual (48 min). The readiness to train forecast is driven by a lower sleep score deviation (0.97 SD) compared to usual (0.97 SD). [D3, E4]
The readiness to train forecast is driven by a higher resting heart rate deviation (1.53 SD) compared to usual (1.53 SD). [D4, E5]
The readiness to train forecast is driven by a higher acute:chronic training load ratio (0.00 ratio) compared to usual (0.00 ratio). [D6, E7]
The fatigue forecast is higher than usual, as it's higher than the average of 2.6 over 28 reports (3). The readiness to train forecast is higher than usual, as it's higher than the average of 6.7 over 28 reports (8). [R1, R2]

Checker flags:
- ['citation_not_used:D1']: The fatigue forecast is off by 0.42 points, as it's typically off by 0.46 points on people the model never saw. The sleep quality forecast is off by 0.42 points, as it's typically off by 0.46 points on people the model never saw.
- ['citation_not_used:D2']: The readiness to train forecast is off by 1.00 points, as it's typically off by 1.01 points on people the model never saw. The sleep quality forecast is off by 1.00 points, as it's typically off by 1.01 points on people the model never saw.
- ['citation_not_used:D3', 'citation_not_used:E4', 'unsupported_inference', 'unsupported_number:35,48', 'direction_mismatch']: The sleep quality forecast is driven by a lower deep sleep time (35 min) compared to usual (48 min). The readiness to train forecast is driven by a lower sleep score deviation (0.97 SD) compared to usual (0.97 SD).
- ['citation_not_used:D4', 'citation_not_used:E5', 'unsupported_number:1.53,1.53']: The readiness to train forecast is driven by a higher resting heart rate deviation (1.53 SD) compared to usual (1.53 SD).
- ['citation_not_used:E7', 'direction_mismatch']: The readiness to train forecast is driven by a higher acute:chronic training load ratio (0.00 ratio) compared to usual (0.00 ratio).
- ['citation_not_used:R1', 'unsupported_inference']: The fatigue forecast is higher than usual, as it's higher than the average of 2.6 over 28 reports (3). The readiness to train forecast is higher than usual, as it's higher than the average of 6.7 over 28 reports (8).

## verified  (p01 2020-03-30)

Your fatigue forecast for this morning is 3, which is normal, indicating you feel refreshed. [P1]
Your readiness to train is forecasted to be 8, which is about the same as your recent average of 7.7 for the past 7 days. [P2]
You slept about the same as usual last night, which was 386 minutes (6 hours and 26 minutes). [E1]
Your Fitbit sleep score was 78 points last night, which is higher than usual, 5 points higher than your average over the previous 28 nights. [E2]
You slept longer than usual last night, with 8 more minutes of REM sleep than your average over the past 28 nights. [E4]
Last self-reported readiness to train (0-10) (yesterday): 8, higher than your average of 6.7 over your last 28 reports. [R2]
You reported feeling 3 out of 5 sore from yesterday, which is higher than your usual average of 2.6. [R1]
Readiness to train forecast driver: acute:chronic training load ratio (7-day vs. 28-day average load) = 0.00 ratio, pushing the forecast toward more ready. [D6]

Checker flags:
- ['citation_not_used:sleep_minutes']: You slept longer than usual last night, with 8 more minutes of REM sleep than your average over the past 28 nights.

