# One line per paragraph or list item: GitHub shows every line break of a release's notes
/^$/ || /^- / { if (text != "") print text; text = $0; if ($0 == "") print ""; next }
{ sub(/^ +/, ""); text = text == "" ? $0 : text " " $0 }
END { if (text != "") print text }
