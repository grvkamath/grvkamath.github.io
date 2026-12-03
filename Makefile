# Local preview for the website. Usage:
#   make setup   # one-time: install gems into vendor/bundle
#   make serve   # preview at http://localhost:4000 (auto-reloads on save)
#   make build   # build once into _site/
#   make clean   # remove build output
#
# Uses Homebrew's ruby@3.3 (same major version GitHub Pages builds with), so it
# works without changing your shell PATH. Install it with: brew install ruby@3.3

RUBY_BIN := $(shell brew --prefix ruby@3.3 2>/dev/null)/bin
export PATH := $(RUBY_BIN):$(PATH)
BUNDLE := $(RUBY_BIN)/bundle
export LANG := en_US.UTF-8
export LC_ALL := en_US.UTF-8

.PHONY: setup serve build clean check-ruby

check-ruby:
	@test -x "$(RUBY_BIN)/ruby" || { echo "Homebrew ruby@3.3 not found. Run: brew install ruby@3.3"; exit 1; }

setup: check-ruby
	$(BUNDLE) config set --local path vendor/bundle
	$(BUNDLE) install

serve: check-ruby
	@$(BUNDLE) check >/dev/null 2>&1 || $(MAKE) setup
	$(BUNDLE) exec jekyll serve --livereload --config _config.yml,_config.dev.yml

build: check-ruby
	@$(BUNDLE) check >/dev/null 2>&1 || $(MAKE) setup
	$(BUNDLE) exec jekyll build

clean:
	rm -rf _site .jekyll-cache .sass-cache
