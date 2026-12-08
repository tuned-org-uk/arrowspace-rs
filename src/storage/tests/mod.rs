#[cfg(test)]
mod test_storage;

#[cfg(all(test, feature = "append"))]
mod test_append_storage;

#[cfg(test)]
mod test_load_from_storage;

#[cfg(test)]
mod test_parquet;
