//! Zero-dependency CSV and JSON tabular parser with real-world missing-value handling.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{MmqregError, Result};

/// Parsed tabular dataset (loaded from CSV or JSON) stored column-wise as strings.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column names in header order.
    pub headers: Vec<String>,
    /// Mapping from column name to index.
    pub index_by_name: HashMap<String, usize>,
    /// Column string vectors.
    pub columns: Vec<Vec<String>>,
    /// Number of rows.
    pub n_rows: usize,
}

/// Returns true if a trimmed cell token represents a missing or non-finite value
/// (blank, `NA`, `N/A`, `NaN`, `null`, `None`, Stata `.` or `.a`..`.z`).
pub fn is_missing_token(raw: &str) -> bool {
    let s = raw.trim();
    if s.is_empty() || s == "." {
        return true;
    }
    if s.len() == 2 && s.starts_with('.') {
        if let Some(ch) = s.as_bytes().get(1) {
            if ch.is_ascii_alphabetic() {
                return true;
            }
        }
    }
    matches!(
        s.to_ascii_lowercase().as_str(),
        "na" | "n/a" | "nan" | "null" | "none" | "inf" | "+inf" | "-inf" | "infinity" | "-infinity"
    )
}

impl CsvTable {
    /// Load a CSV or JSON file based on extension/content (auto-detects `.json` or leading `[`/`{`).
    pub fn from_path(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            MmqregError::ParseError(format!("failed to read {}: {e}", path.display()))
        })?;
        let trimmed = text.trim_start();
        let is_json = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("json"))
            || trimmed.starts_with('[')
            || trimmed.starts_with('{');
        if is_json {
            Self::parse_json(&text)
        } else {
            Self::parse_csv(&text)
        }
    }

    /// Parse CSV content from a string.
    pub fn parse_csv(text: &str) -> Result<Self> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let hdr_line = lines
            .next()
            .ok_or_else(|| MmqregError::ParseError("CSV has no header row".into()))?;
        let hdr_clean = hdr_line.strip_prefix('\u{feff}').unwrap_or(hdr_line);
        let headers = split_csv_line(hdr_clean);
        if headers.is_empty() {
            return Err(MmqregError::ParseError("CSV header is empty".into()));
        }
        let mut index_by_name = HashMap::new();
        for (i, h) in headers.iter().enumerate() {
            index_by_name.insert(h.clone(), i);
        }
        let ncols = headers.len();
        let mut columns: Vec<Vec<String>> = vec![Vec::new(); ncols];
        let mut n_rows = 0usize;
        for (row_idx, line) in lines.enumerate() {
            let fields = split_csv_line(line);
            if fields.len() != ncols {
                return Err(MmqregError::ParseError(format!(
                    "CSV row {} has {} fields, expected {ncols}",
                    row_idx + 2,
                    fields.len()
                )));
            }
            for (c, val) in fields.into_iter().enumerate() {
                columns[c].push(val);
            }
            n_rows += 1;
        }
        Ok(Self {
            headers,
            index_by_name,
            columns,
            n_rows,
        })
    }

    /// Parse JSON tabular data: either an array of row objects `[{"y": 1.0, ...}, ...]`
    /// or a column-oriented object `{"y": [1.0, ...], "x": [2.0, ...]}`.
    pub fn parse_json(text: &str) -> Result<Self> {
        let mut parser = JsonParser::new(text);
        let root = parser.parse_value()?;
        parser.skip_ws();
        if !parser.is_eof() {
            return Err(MmqregError::ParseError(
                "trailing characters after JSON document".into(),
            ));
        }

        match root {
            JsonVal::Array(rows) => {
                if rows.is_empty() {
                    return Err(MmqregError::ParseError("JSON array is empty".into()));
                }
                let mut headers: Vec<String> = Vec::new();
                let mut index_by_name: HashMap<String, usize> = HashMap::new();
                for row in &rows {
                    let JsonVal::Object(entries) = row else {
                        return Err(MmqregError::ParseError(
                            "JSON row-array elements must be objects".into(),
                        ));
                    };
                    for (k, _) in entries {
                        if !index_by_name.contains_key(k) {
                            let idx = headers.len();
                            headers.push(k.clone());
                            index_by_name.insert(k.clone(), idx);
                        }
                    }
                }
                let ncols = headers.len();
                let n_rows = rows.len();
                let mut columns: Vec<Vec<String>> = vec![vec![String::new(); n_rows]; ncols];
                for (r_idx, row) in rows.into_iter().enumerate() {
                    if let JsonVal::Object(entries) = row {
                        for (k, v) in entries {
                            if let Some(&c_idx) = index_by_name.get(&k) {
                                columns[c_idx][r_idx] = json_scalar_to_cell(&v)?;
                            }
                        }
                    }
                }
                Ok(Self {
                    headers,
                    index_by_name,
                    columns,
                    n_rows,
                })
            }
            JsonVal::Object(cols_obj) => {
                if cols_obj.is_empty() {
                    return Err(MmqregError::ParseError("JSON object is empty".into()));
                }
                let mut headers = Vec::with_capacity(cols_obj.len());
                let mut index_by_name = HashMap::with_capacity(cols_obj.len());
                let mut columns = Vec::with_capacity(cols_obj.len());
                let mut expected_rows: Option<usize> = None;
                for (k, v) in cols_obj {
                    let JsonVal::Array(vals) = v else {
                        return Err(MmqregError::ParseError(format!(
                            "JSON column '{k}' must be an array"
                        )));
                    };
                    if let Some(exp) = expected_rows {
                        if vals.len() != exp {
                            return Err(MmqregError::ParseError(format!(
                                "JSON column '{k}' length {} != expected {exp}",
                                vals.len()
                            )));
                        }
                    } else {
                        expected_rows = Some(vals.len());
                    }
                    let mut col_str = Vec::with_capacity(vals.len());
                    for item in vals {
                        col_str.push(json_scalar_to_cell(&item)?);
                    }
                    let idx = headers.len();
                    headers.push(k.clone());
                    index_by_name.insert(k, idx);
                    columns.push(col_str);
                }
                Ok(Self {
                    headers,
                    index_by_name,
                    columns,
                    n_rows: expected_rows.unwrap_or(0),
                })
            }
            _ => Err(MmqregError::ParseError(
                "JSON root must be an array of objects or a column-oriented object".into(),
            )),
        }
    }

    /// Return row indices that have non-missing finite numeric values in all `f64_cols`
    /// and non-missing tokens in all `id_cols`, together with `n_missing_dropped`.
    pub fn complete_row_indices(
        &self,
        f64_cols: &[&str],
        id_cols: &[&str],
    ) -> Result<(Vec<usize>, usize)> {
        let mut num_indices = Vec::with_capacity(f64_cols.len());
        for &name in f64_cols {
            let &idx = self
                .index_by_name
                .get(name)
                .ok_or_else(|| MmqregError::InvalidInput(format!("missing column: {name}")))?;
            num_indices.push((name, idx));
        }
        let mut cat_indices = Vec::with_capacity(id_cols.len());
        for &name in id_cols {
            let &idx = self
                .index_by_name
                .get(name)
                .ok_or_else(|| MmqregError::InvalidInput(format!("missing column: {name}")))?;
            cat_indices.push(idx);
        }

        let mut keep = Vec::with_capacity(self.n_rows);
        for r in 0..self.n_rows {
            let mut ok = true;
            for &(name, idx) in &num_indices {
                let tok = self.columns[idx][r].trim();
                if is_missing_token(tok) {
                    ok = false;
                    break;
                }
                let parsed: f64 = tok.parse().map_err(|_| {
                    MmqregError::ParseError(format!(
                        "non-numeric value '{tok}' in column '{name}' row {}",
                        r + 2
                    ))
                })?;
                if !parsed.is_finite() {
                    ok = false;
                    break;
                }
            }
            if !ok {
                continue;
            }
            for &idx in &cat_indices {
                if is_missing_token(&self.columns[idx][r]) {
                    ok = false;
                    break;
                }
            }
            if ok {
                keep.push(r);
            }
        }
        let dropped = self.n_rows.saturating_sub(keep.len());
        Ok((keep, dropped))
    }

    /// Extract a finite `f64` column by name across all rows (errors on missing/non-finite).
    pub fn get_f64(&self, name: &str) -> Result<Vec<f64>> {
        let rows: Vec<usize> = (0..self.n_rows).collect();
        self.get_f64_rows(name, &rows)
    }

    /// Extract a finite `f64` column by name for a subset of row indices.
    pub fn get_f64_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<f64>> {
        let &idx = self
            .index_by_name
            .get(name)
            .ok_or_else(|| MmqregError::InvalidInput(format!("missing CSV column: {name}")))?;
        let col = &self.columns[idx];
        let mut out = Vec::with_capacity(rows.len());
        for &r in rows {
            let s = col[r].trim();
            let v: f64 = s.parse().map_err(|_| {
                MmqregError::ParseError(format!(
                    "non-numeric value '{s}' in column '{name}' row {}",
                    r + 2
                ))
            })?;
            if !v.is_finite() {
                return Err(MmqregError::NonFiniteData(format!(
                    "non-finite value in column '{name}' row {}",
                    r + 2
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Extract a categorical/ID column mapped deterministically to `u32` IDs across all rows.
    pub fn get_id_u32(&self, name: &str) -> Result<Vec<u32>> {
        let rows: Vec<usize> = (0..self.n_rows).collect();
        self.get_id_u32_rows(name, &rows)
    }

    /// Extract a categorical/ID column mapped deterministically to `u32` IDs for a subset of rows.
    pub fn get_id_u32_rows(&self, name: &str, rows: &[usize]) -> Result<Vec<u32>> {
        let &idx = self
            .index_by_name
            .get(name)
            .ok_or_else(|| MmqregError::InvalidInput(format!("missing CSV column: {name}")))?;
        let col = &self.columns[idx];
        let mut map: HashMap<String, u32> = HashMap::new();
        let mut out = Vec::with_capacity(rows.len());
        let mut all_u32 = true;
        for &r in rows {
            let trimmed = col[r].trim();
            if trimmed.parse::<u32>().is_err() {
                all_u32 = false;
                break;
            }
        }
        if all_u32 {
            for &r in rows {
                let parsed = col[r].trim().parse::<u32>().map_err(|_| {
                    MmqregError::ParseError(format!("invalid u32 id in column '{name}'"))
                })?;
                out.push(parsed);
            }
            return Ok(out);
        }
        for &r in rows {
            let trimmed = col[r].trim();
            // Normalize integer-valued floats like "6.0" -> "6" for clean categorical IDs
            let key = if let Ok(fv) = trimmed.parse::<f64>() {
                if fv.is_finite() && fv.fract() == 0.0 && fv >= 0.0 && fv <= (u32::MAX as f64) {
                    (fv as u32).to_string()
                } else {
                    trimmed.to_string()
                }
            } else {
                trimmed.to_string()
            };
            let next = map.len() as u32;
            let id = *map.entry(key).or_insert(next);
            out.push(id);
        }
        Ok(out)
    }
}

fn split_csv_line(line: &str) -> Vec<String> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' {
            in_quotes = true;
        } else if ch == ',' {
            fields.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(ch);
        }
    }
    fields.push(cur.trim().to_string());
    fields
}

enum JsonVal {
    Null,
    Bool(bool),
    Number(String),
    String(String),
    Array(Vec<JsonVal>),
    Object(Vec<(String, JsonVal)>),
}

fn json_scalar_to_cell(v: &JsonVal) -> Result<String> {
    match v {
        JsonVal::Null => Ok(String::new()),
        JsonVal::Bool(b) => Ok(if *b { "1".into() } else { "0".into() }),
        JsonVal::Number(s) => Ok(s.clone()),
        JsonVal::String(s) => Ok(s.clone()),
        JsonVal::Array(_) | JsonVal::Object(_) => Err(MmqregError::ParseError(
            "nested array/object not supported as tabular JSON cell".into(),
        )),
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(text: &'a str) -> Self {
        Self {
            bytes: text.as_bytes(),
            pos: 0,
        }
    }

    fn is_eof(&self) -> bool {
        self.pos >= self.bytes.len()
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn parse_value(&mut self) -> Result<JsonVal> {
        self.skip_ws();
        let Some(b) = self.peek() else {
            return Err(MmqregError::ParseError("unexpected EOF in JSON".into()));
        };
        match b {
            b'{' => self.parse_object(),
            b'[' => self.parse_array(),
            b'"' => self.parse_string().map(JsonVal::String),
            b't' => self.parse_literal(b"true", JsonVal::Bool(true)),
            b'f' => self.parse_literal(b"false", JsonVal::Bool(false)),
            b'n' => self.parse_literal(b"null", JsonVal::Null),
            b'-' | b'0'..=b'9' => self.parse_number(),
            other => Err(MmqregError::ParseError(format!(
                "unexpected JSON byte '{}' at offset {}",
                other as char, self.pos
            ))),
        }
    }

    fn parse_literal(&mut self, lit: &[u8], val: JsonVal) -> Result<JsonVal> {
        if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
            self.pos += lit.len();
            Ok(val)
        } else {
            Err(MmqregError::ParseError(format!(
                "invalid JSON literal at offset {}",
                self.pos
            )))
        }
    }

    fn parse_number(&mut self) -> Result<JsonVal> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        while let Some(b) = self.peek() {
            if matches!(b, b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
                self.pos += 1;
            } else {
                break;
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| MmqregError::ParseError("invalid UTF-8 in JSON number".into()))?;
        Ok(JsonVal::Number(s.to_string()))
    }

    fn parse_string(&mut self) -> Result<String> {
        if self.peek() != Some(b'"') {
            return Err(MmqregError::ParseError("expected '\"' in JSON".into()));
        }
        self.pos += 1;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            self.pos += 1;
            if b == b'"' {
                return Ok(out);
            }
            if b == b'\\' {
                if self.pos >= self.bytes.len() {
                    return Err(MmqregError::ParseError(
                        "unterminated escape in JSON string".into(),
                    ));
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    _ => out.push(esc as char),
                }
            } else {
                out.push(b as char);
            }
        }
        Err(MmqregError::ParseError("unterminated JSON string".into()))
    }

    fn parse_array(&mut self) -> Result<JsonVal> {
        self.pos += 1; // '['
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JsonVal::Array(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JsonVal::Array(items));
                }
                _ => {
                    return Err(MmqregError::ParseError(format!(
                        "expected ',' or ']' in JSON array at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }

    fn parse_object(&mut self) -> Result<JsonVal> {
        self.pos += 1; // '{'
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JsonVal::Object(entries));
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            if self.peek() != Some(b':') {
                return Err(MmqregError::ParseError(format!(
                    "expected ':' after JSON key '{key}' at offset {}",
                    self.pos
                )));
            }
            self.pos += 1;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JsonVal::Object(entries));
                }
                _ => {
                    return Err(MmqregError::ParseError(format!(
                        "expected ',' or '}}' in JSON object at offset {}",
                        self.pos
                    )))
                }
            }
        }
    }
}
