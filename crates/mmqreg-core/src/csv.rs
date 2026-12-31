//! Minimal zero-dependency CSV table parser for CLI consumption.

use std::collections::HashMap;
use std::path::Path;

use crate::error::{MmqregError, Result};

/// Parsed tabular CSV dataset stored column-wise as strings.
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

impl CsvTable {
    /// Load a CSV file with a header row.
    pub fn from_path(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            MmqregError::ParseError(format!("failed to read {}: {e}", path.display()))
        })?;
        Self::parse_csv(&text)
    }

    /// Parse CSV content from a string.
    pub fn parse_csv(text: &str) -> Result<Self> {
        let mut lines = text.lines().filter(|l| !l.trim().is_empty());
        let hdr_line = lines
            .next()
            .ok_or_else(|| MmqregError::ParseError("CSV has no header row".into()))?;
        let headers = split_csv_line(hdr_line);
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

    /// Extract a finite `f64` column by name.
    pub fn get_f64(&self, name: &str) -> Result<Vec<f64>> {
        let &idx = self
            .index_by_name
            .get(name)
            .ok_or_else(|| MmqregError::InvalidInput(format!("missing CSV column: {name}")))?;
        let mut out = Vec::with_capacity(self.n_rows);
        for (r, s) in self.columns[idx].iter().enumerate() {
            let v: f64 = s.trim().parse().map_err(|_| {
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

    /// Extract a categorical/ID column mapped deterministically to `u32` IDs.
    pub fn get_id_u32(&self, name: &str) -> Result<Vec<u32>> {
        let &idx = self
            .index_by_name
            .get(name)
            .ok_or_else(|| MmqregError::InvalidInput(format!("missing CSV column: {name}")))?;
        let mut map: HashMap<&str, u32> = HashMap::new();
        let mut out = Vec::with_capacity(self.n_rows);
        for s in &self.columns[idx] {
            let trimmed = s.trim();
            if let Ok(parsed) = trimmed.parse::<u32>() {
                out.push(parsed);
            } else {
                let next = map.len() as u32;
                let id = *map.entry(trimmed).or_insert(next);
                out.push(id);
            }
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
