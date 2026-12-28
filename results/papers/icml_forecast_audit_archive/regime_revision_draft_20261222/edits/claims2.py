import sys
sys.path.insert(0, "/tmp/claude-1018/s/533246995823/scratchpad/rev")
from doc import Doc
c = Doc("/tmp/claude-1018/s/533246995823/scratchpad/draft/docs/CLAIMS.md.in")
c.sub("and 22.4 and 23.9 with a validated number of trees.", "and 22.4 and 23.9 with a larger model (255 leaves, number of trees chosen by validation), or 15 and 16 relative to the held-out loss.")
c.sub("One reading removes about a fifth, and 40 to 83% is left at the other end of the evening.", "One reading removes 14 to 20%, and 40 to 83% is left at the other end of the evening. TimesFM 2.5 kept 10 to 23% after eight passes at 16:00.")
c.sub("and Chronos-Bolt Tiny 60% and 76%.", "and Chronos-Bolt Tiny 60% and 76% (in SENSE hiding the new readings alone gives 59%).")
c.sub("cut the median absolute gap from 8.96 to 0.90 points.", "cut the median absolute gap from 8.96 to 0.90 points. COVID-19 cases kept 5.9 points with TimesFM 3.0 and 7.2 with T0 gamma, the only two intervals above zero.")
c.sub("(median 8.96 points). In 13 cases", "(median 8.96 points, or 9.34 when the difference in optimism is divided by the held-out loss). In 13 cases")
c.sub("and 10 and 15 after one. After training at midnight", "and 10 and 15 after one. Validation at 16:00 would have stopped at 26 and 15 points, and relative to the held-out loss the two gaps after eight passes are 26 and 60. After training at midnight")
c.save()
