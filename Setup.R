# Setup.R – run once after cloning the repo
# Installs the exact package versions recorded in renv.lock
if (!requireNamespace("renv", quietly = TRUE)) install.packages("renv")
renv::restore()