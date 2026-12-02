#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>
#include <time.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
#endif

#define MAX_WORDS 8000
#define MAX_LEN   300

#define NEW_PER_SESSION 10

#define MIN_RECORDS_FOR_AI 50

#define WORDS_FILE   "words.csv"
#define HISTORY_FILE "history.csv"

typedef struct {
    char english[MAX_LEN];
    char chinese[MAX_LEN];
    int right;
    int wrong;
    long last_seen;
    int in_pool;
} Word;

typedef struct {
    int word;
    long time;
    int correct;
} Record;

Word words[MAX_WORDS];
int word_count = 0;

Record *records = NULL;
int record_count = 0;

#define N_FEATURES 5

double weights[N_FEATURES];
const char *feature_names[N_FEATURES] = {
    "偏差項（基本難度）",
    "之前答對次數",
    "之前答錯次數",
    "距離上次複習的時間",
    "單字長度",
};

double sigmoid(double z) {
    return 1.0 / (1.0 + exp(-z));
}

void make_features(int right, int wrong, long last_seen, long now,
                   const char *english, double x[]) {
    double hours = 0;
    if (last_seen > 0) hours = (now - last_seen) / 3600.0;
    if (hours < 0) hours = 0;

    x[0] = 1.0;
    x[1] = right;
    x[2] = wrong;
    x[3] = log(1.0 + hours);
    x[4] = strlen(english) / 10.0;
}

double predict(const double x[]) {
    double z = 0;
    for (int j = 0; j < N_FEATURES; j++) z += weights[j] * x[j];
    return sigmoid(z);
}

double (*train_x)[N_FEATURES] = NULL;
int *train_y = NULL;

void build_dataset(void) {
    train_x = malloc(sizeof(*train_x) * (record_count + 1));
    train_y = malloc(sizeof(int) * (record_count + 1));

    int *r = calloc(word_count, sizeof(int));
    int *w = calloc(word_count, sizeof(int));
    long *last = calloc(word_count, sizeof(long));

    for (int i = 0; i < record_count; i++) {
        int k = records[i].word;
        make_features(r[k], w[k], last[k], records[i].time,
                      words[k].english, train_x[i]);
        train_y[i] = records[i].correct;

        if (records[i].correct) r[k]++; else w[k]++;
        last[k] = records[i].time;
    }
    free(r); free(w); free(last);
}

void train(int from, int to) {
    double lr = 0.05;
    int epochs = 2000;
    int n = to - from;

    for (int j = 0; j < N_FEATURES; j++) weights[j] = 0;
    if (n <= 0) return;

    for (int ep = 0; ep < epochs; ep++) {
        double grad[N_FEATURES] = {0};
        for (int i = from; i < to; i++) {
            double err = predict(train_x[i]) - train_y[i];
            for (int j = 0; j < N_FEATURES; j++) grad[j] += err * train_x[i][j];
        }
        for (int j = 0; j < N_FEATURES; j++)
            weights[j] -= lr * grad[j] / n;
    }
}

double accuracy(int from, int to) {
    int ok = 0;
    for (int i = from; i < to; i++) {
        int guess = predict(train_x[i]) >= 0.5;
        if (guess == train_y[i]) ok++;
    }
    return to > from ? (double)ok / (to - from) : 0;
}

void trim_newline(char *s) {
    s[strcspn(s, "\r\n")] = '\0';
}

void normalize(char *s) {
    char *start = s;
    while (isspace((unsigned char)*start)) start++;
    memmove(s, start, strlen(start) + 1);
    int len = strlen(s);
    while (len > 0 && isspace((unsigned char)s[len - 1])) s[--len] = '\0';
    for (int i = 0; s[i]; i++) s[i] = tolower((unsigned char)s[i]);
}

int load_words(void) {
    FILE *f = fopen(WORDS_FILE, "r");
    if (!f) {
        printf("找不到 %s，請確認它跟程式在同一個資料夾！\n", WORDS_FILE);
        return 0;
    }
    char line[MAX_LEN * 2];
    fgets(line, sizeof(line), f);
    while (fgets(line, sizeof(line), f) && word_count < MAX_WORDS) {
        trim_newline(line);
        char *comma = strchr(line, ',');
        if (!comma) continue;
        *comma = '\0';
        Word *w = &words[word_count];
        strncpy(w->english, line, MAX_LEN - 1);
        strncpy(w->chinese, comma + 1, MAX_LEN - 1);
        w->right = w->wrong = 0;
        w->last_seen = 0;
        w->in_pool = 0;
        word_count++;
    }
    fclose(f);
    return word_count;
}

int find_word(const char *english) {
    for (int i = 0; i < word_count; i++)
        if (strcmp(words[i].english, english) == 0) return i;
    return -1;
}

void load_history(void) {
    FILE *f = fopen(HISTORY_FILE, "r");
    if (!f) return;

    int capacity = 1000;
    records = malloc(sizeof(Record) * capacity);

    char line[MAX_LEN * 2];
    fgets(line, sizeof(line), f);
    while (fgets(line, sizeof(line), f)) {
        char english[MAX_LEN];
        long t;
        int correct;
        if (sscanf(line, "%ld,%[^,],%d", &t, english, &correct) != 3) continue;
        int idx = find_word(english);
        if (idx < 0) continue;

        if (record_count == capacity) {
            capacity *= 2;
            records = realloc(records, sizeof(Record) * capacity);
        }
        records[record_count].word = idx;
        records[record_count].time = t;
        records[record_count].correct = correct;
        record_count++;

        if (correct) words[idx].right++; else words[idx].wrong++;
        words[idx].last_seen = t;
    }
    fclose(f);
}

void save_answer(const char *english, int correct) {
    FILE *check = fopen(HISTORY_FILE, "r");
    int is_new = (check == NULL);
    if (check) fclose(check);

    FILE *f = fopen(HISTORY_FILE, "a");
    if (!f) return;
    if (is_new) fprintf(f, "time,english,correct\n");
    fprintf(f, "%ld,%s,%d\n", (long)time(NULL), english, correct);
    fclose(f);
}

int ai_ready = 0;

void build_pool(void) {
    int *unseen = malloc(sizeof(int) * word_count);
    int n_unseen = 0;
    for (int i = 0; i < word_count; i++) {
        if (words[i].right + words[i].wrong > 0) words[i].in_pool = 1;
        else unseen[n_unseen++] = i;
    }
    for (int k = 0; k < NEW_PER_SESSION && n_unseen > 0; k++) {
        int j = rand() % n_unseen;
        words[unseen[j]].in_pool = 1;
        unseen[j] = unseen[--n_unseen];
    }
    free(unseen);
}

double recall_prob(Word *w) {
    double x[N_FEATURES];
    make_features(w->right, w->wrong, w->last_seen, (long)time(NULL), w->english, x);
    return predict(x);
}

double get_weight(Word *w) {
    if (ai_ready) return (1.0 - recall_prob(w)) + 0.05;

    double weight = 1.0 + w->wrong * 2.0 - w->right * 0.3;
    if (weight > 5.0) weight = 5.0;
    return weight < 0.2 ? 0.2 : weight;
}

int pick_word(int prev) {
    double total = 0;
    int last = 0;
    for (int i = 0; i < word_count; i++)
        if (words[i].in_pool && i != prev) total += get_weight(&words[i]);

    double r = (double)rand() / RAND_MAX * total;
    for (int i = 0; i < word_count; i++) {
        if (!words[i].in_pool || i == prev) continue;
        last = i;
        r -= get_weight(&words[i]);
        if (r <= 0) return i;
    }
    return last;
}

void report(void) {
    printf("===== AI 模型分析報告 =====\n\n");
    printf("作答紀錄：%d 筆\n", record_count);
    if (record_count < MIN_RECORDS_FOR_AI) {
        printf("資料還不夠（至少要 %d 筆），多練習幾次再來看！\n", MIN_RECORDS_FOR_AI);
        return;
    }

    int split = record_count * 8 / 10;

    int correct_total = 0;
    for (int i = 0; i < record_count; i++) correct_total += train_y[i];
    printf("整體答對率：%.1f%%\n\n", 100.0 * correct_total / record_count);

    int test_correct = 0;
    for (int i = split; i < record_count; i++) test_correct += train_y[i];
    int test_n = record_count - split;
    double baseline = test_correct * 2 >= test_n
                    ? (double)test_correct / test_n
                    : 1.0 - (double)test_correct / test_n;

    train(0, split);
    printf("訓練資料：%d 筆，測試資料：%d 筆\n", split, test_n);
    printf("訓練準確率：%.1f%%\n", 100 * accuracy(0, split));
    printf("測試準確率：%.1f%%   ← 模型沒看過的資料\n", 100 * accuracy(split, record_count));
    printf("對照組（永遠猜大多數）：%.1f%%\n\n", 100 * baseline);

    train(0, record_count);
    printf("模型學到的權重（正數 = 讓你更容易答對，負數 = 更容易答錯）：\n");
    for (int j = 0; j < N_FEATURES; j++)
        printf("  %-24s %+.3f\n", feature_names[j], weights[j]);

    printf("\n解讀：\n");
    printf("  距離上次複習越久 → %s\n",
           weights[3] < 0 ? "越容易忘記（符合遺忘曲線！）" : "影響不明顯，可能需要更多資料");
    printf("  之前答錯越多次   → %s\n",
           weights[2] < 0 ? "越容易再答錯，代表這些是你的弱點字" : "影響不明顯");

    printf("\nAI 預測你現在最可能忘記的 5 個字：\n");
    int used[MAX_WORDS] = {0};
    for (int k = 0; k < 5; k++) {
        int best = -1;
        double best_p = 2;
        for (int i = 0; i < word_count; i++) {
            if (used[i] || words[i].right + words[i].wrong == 0) continue;
            double p = recall_prob(&words[i]);
            if (p < best_p) { best_p = p; best = i; }
        }
        if (best < 0) break;
        used[best] = 1;
        printf("  %-16s %-12s 記得的機率 %.0f%%\n",
               words[best].english, words[best].chinese, 100 * best_p);
    }
}

int main(int argc, char *argv[]) {
#ifdef _WIN32
    SetConsoleOutputCP(CP_UTF8);
#endif
    srand((unsigned)time(NULL));

    if (!load_words()) return 1;
    load_history();
    build_dataset();

    if (argc > 1 && strcmp(argv[1], "report") == 0) {
        report();
        return 0;
    }

    if (record_count >= MIN_RECORDS_FOR_AI) {
        train(0, record_count);
        ai_ready = 1;
    }
    build_pool();

    printf("嗨！我是你的英文單字小老師！\n");
    printf("單字庫共有 %d 個字，這次會加入 %d 個新單字。\n", word_count, NEW_PER_SESSION);
    if (ai_ready)
        printf("AI 模式：已從你的 %d 筆作答紀錄學習，會優先考你快忘記的字。\n", record_count);
    else
        printf("目前作答紀錄 %d 筆，累積到 %d 筆後 AI 會開始幫你挑題目。\n",
               record_count, MIN_RECORDS_FOR_AI);
    printf("我說中文，你打英文。輸入 q 可以結束。\n\n");

    int score = 0, total = 0, prev = -1;
    char answer[MAX_LEN];

    while (1) {
        int idx = pick_word(prev);
        prev = idx;
        Word *w = &words[idx];

        printf("「%s」的英文是？ ", w->chinese);
        if (!fgets(answer, sizeof(answer), stdin)) break;
        normalize(answer);
        if (strcmp(answer, "q") == 0) break;

        total++;
        int ok = strcmp(answer, w->english) == 0;
        if (ok) {
            score++;
            w->right++;
            printf("答對了！\n\n");
        } else {
            w->wrong++;
            printf("可惜～正確答案是 %s，我會多考你這個字！\n\n", w->english);
        }
        w->last_seen = (long)time(NULL);
        save_answer(w->english, ok);
    }

    printf("\n今天答對 %d / %d 題！\n", score, total);
    printf("想看 AI 分析報告，請輸入：.\\vocab_bot report\n");
    printf("掰掰，下次見！\n");

    free(records); free(train_x); free(train_y);
    return 0;
}
