library(tidyverse)
library(showtext)
library(ggh4x)

# Load a font that supports these arrows and name it "Helvetica"
# 'Arimo' is a Google Font that is metrically compatible with Helvetica
font_add_google("Arimo", "Helvetica")
showtext_auto()

# global variables ----
setwd("Developer/paper__be-mwb-model/")
bg_color <- "white"
font_family <- "Helvetica"
base_size <- 34
results_dir <- "data/results/"
ordered_questions <- c("safe", "beautiful", "lively", "wealthy", "boring", "depressing")

# load  data ----
# Matches files like: incremental_finetuning_results_Singapore_30.csv
file_list <- list.files(path = results_dir, 
                        pattern = "incremental_finetuning_results_.*_30\\.csv", 
                        full.names = TRUE)

df_all <- file_list %>%
  map_df(~{
    # Extract country name from the filename
    country_name <- str_extract(basename(.x), "(?<=results_).*(?=_30)")
    read_csv(.x) %>% mutate(country = country_name)
  })

# compute RMSE and prepare for long format ----
df_processed <- df_all %>%
  mutate(rmse = sqrt(mse)) %>%
  select(country, question, n_samples, repetition, rmse, accuracy)

# prepare x-axis labels ----
# x-axis labels per country (since max_n might vary)
df_processed <- df_processed %>%
  group_by(country, question) %>%
  mutate(max_n = max(n_samples)) %>%
  ungroup() %>%
  mutate(
    label_budget = case_when(
      n_samples == 0 ~ "Zero-shot",
      n_samples == max_n ~ "All data",
      TRUE ~ paste0("n = ", n_samples)
    ),
    label_budget = factor(
      label_budget,
      levels = c(
        "Zero-shot",
        paste0("n = ", sort(unique(n_samples[n_samples > 0 & n_samples < max(n_samples)]))), 
        "All data"
      )
    )
  )

# pivot long to handle both metrics simultaneously ----
df_long <- df_processed %>%
  pivot_longer(
    cols = c(accuracy, rmse),
    names_to = "metric",
    values_to = "value"
  ) %>%
  mutate(
    metric = factor(metric, 
                    levels = c("accuracy", "rmse"),
                    labels = c("Accuracy\n(\u2191 better)", "RMSE\n(\u2193 better)"))
  )

# aggregate: mean + 95% CI over repetitions ----
summary_df <- df_long %>%
  group_by(country, question, label_budget, metric) %>%
  summarise(
    mean_val = mean(value, na.rm = TRUE),
    sd_val   = sd(value, na.rm = TRUE),
    n_count  = n(),
    se       = sd_val / sqrt(n_count),
    ci_low   = mean_val - 1.96 * se,
    ci_high  = mean_val + 1.96 * se,
    .groups  = "drop"
  )
summary_df <- summary_df %>%
  mutate(question = factor(question, levels = ordered_questions))

# plot ----
p <- summary_df %>%
  ggplot(
    aes(
      x = label_budget,
      y = mean_val,
      group = question,
      color = question,
      fill  = question
    )
  ) +
  geom_ribbon(
    aes(ymin = ci_low, ymax = ci_high),
    alpha = 0.15,
    color = NA
  ) +
  geom_line(linewidth = 1) +
  geom_vline(
    xintercept = "n = 100", # Change this to your specific factor label
    color = "red", 
    linetype = "dashed", 
    linewidth = 1,
    alpha = 0.8
  ) +
  geom_point(size = 1.5) +
  scale_x_discrete(expand = c(0, 0.05)) +
  theme_minimal(base_family = font_family, base_size = base_size) +
  theme(
    panel.grid = element_blank(),
    plot.background = element_rect(color = NA, fill = bg_color),
    panel.border = element_rect(fill = NA, color = "grey80"),
    strip.placement = "outside",
    strip.text.y.left = element_text(face = "bold", size = rel(1), angle = 90),
    axis.text.x = element_text(angle = 90, vjust = 0.5, hjust = 1, size = rel(0.7)),
    strip.text = element_text(face = "bold", size = rel(0.9)),
    plot.title = element_text(hjust = 0.5, face = "bold", size = base_size, margin = margin(b = 0)),
    legend.margin = margin(t = 0, r = 0, b = 0, l = 0),
    legend.box.margin = margin(t = -25, r = 0, b = 0, l = 0), # Negative top margin pulls it up
    legend.position = "bottom",
    plot.margin = margin(5, 5, 1, 5)
  ) +
  facet_grid(metric ~ country, scales = "free_y", switch = "y") +
  facetted_pos_scales(
    y = list(
      # Row 1: Accuracy
      metric == "Accuracy\n(\u2191 better)" ~ scale_y_continuous(
        limits = c(0.37, 0.7), 
        breaks = seq(0.4, 0.7, 0.3),
        expand = c(0, 0)
      ),
      # Row 2: RMSE
      metric == "RMSE\n(\u2193 better)" ~ scale_y_continuous(
        limits = c(1.8, 3), 
        # breaks = seq(1.8, 3, 1.5),
        breaks = c(1.8, 3),
        expand = c(0, 0)
      )
    )
  ) +
  guides(color = guide_legend(nrow = 1), fill = guide_legend(nrow = 1)) +
  labs(
    title = "Participants from",
    x = "Num. rated images, by respective participants, used for fine-tuning",
    y = NULL,
    color = "Perceptual indicator",
    fill  = "Perceptual indicator",
)

p

ggsave(
  "cross-country-performance-grid.pdf",
  plot = p,
  device = "pdf",
  path = "img/",
  height = 8, 
  width = 25, # Wide width to accommodate 5 columns
  scale = 1,
  dpi = 300
)

