//! Atom payloads used by the native compiler. The atom's arena index, not
//! its payload, identifies an imported Python atom.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Operator {
    Add,
    Mul,
    Pow,
    Neg,
    Inv,
    Conditional,
    Where,
    MaskAnd,
    MaskOr,
    MaskNot,
    Mean,
    Sum,
    GroupSum,
    Min,
    Max,
    Prod,
    Isel,
    Sel,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    At,
    DeferredGrad,
}

impl Operator {
    fn parse(value: &str) -> Option<Self> {
        Some(match value {
            "add" => Self::Add,
            "mul" => Self::Mul,
            "pow" => Self::Pow,
            "neg" => Self::Neg,
            "inv" => Self::Inv,
            "conditional" => Self::Conditional,
            "where" => Self::Where,
            "mask_and" => Self::MaskAnd,
            "mask_or" => Self::MaskOr,
            "mask_not" => Self::MaskNot,
            "mean" => Self::Mean,
            "sum" => Self::Sum,
            "group_sum" => Self::GroupSum,
            "min" => Self::Min,
            "max" => Self::Max,
            "prod" => Self::Prod,
            "isel" => Self::Isel,
            "sel" => Self::Sel,
            "==" => Self::Eq,
            "!=" => Self::Ne,
            "<" => Self::Lt,
            "<=" => Self::Le,
            ">" => Self::Gt,
            ">=" => Self::Ge,
            "at" => Self::At,
            "deferred_grad" => Self::DeferredGrad,
            _ => return None,
        })
    }

    fn name(self) -> &'static str {
        match self {
            Self::Add => "add",
            Self::Mul => "mul",
            Self::Pow => "pow",
            Self::Neg => "neg",
            Self::Inv => "inv",
            Self::Conditional => "conditional",
            Self::Where => "where",
            Self::MaskAnd => "mask_and",
            Self::MaskOr => "mask_or",
            Self::MaskNot => "mask_not",
            Self::Mean => "mean",
            Self::Sum => "sum",
            Self::GroupSum => "group_sum",
            Self::Min => "min",
            Self::Max => "max",
            Self::Prod => "prod",
            Self::Isel => "isel",
            Self::Sel => "sel",
            Self::Eq => "==",
            Self::Ne => "!=",
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::At => "at",
            Self::DeferredGrad => "deferred_grad",
        }
    }
}

/// Scalars needed by future native passes are typed, without imposing a
/// fixed-width integer limit or changing Python floating-point semantics.
/// Metadata not yet interpreted in Rust remains identified by its atom ID.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum AtomPayload {
    Symbol(String),
    OpaqueSymbol,
    Integer(String),
    OpaqueInteger,
    Float(u64),
    AxisIndex(String),
    Operator(Operator),
    NamedAxis,
    Coordinate,
    Quantity,
    Opaque,
}

impl AtomPayload {
    pub(crate) fn from_spec(kind: &str, value: String) -> Result<Self, String> {
        match kind {
            "symbol" => Ok(Self::Symbol(value)),
            "opaque_symbol" if value.is_empty() => Ok(Self::OpaqueSymbol),
            "integer" if is_canonical_integer(&value) => Ok(Self::Integer(value)),
            "opaque_integer" if value.is_empty() => Ok(Self::OpaqueInteger),
            "axis_index" if is_canonical_integer(&value) => Ok(Self::AxisIndex(value)),
            "float" if value.len() == 16 => u64::from_str_radix(&value, 16)
                .map(Self::Float)
                .map_err(|_| "Invalid floating-point bit pattern.".to_string()),
            "operator" => Operator::parse(&value)
                .map(Self::Operator)
                .ok_or_else(|| format!("Unknown native operator {value:?}.")),
            "named_axis" if value.is_empty() => Ok(Self::NamedAxis),
            "coordinate" if value.is_empty() => Ok(Self::Coordinate),
            "quantity" if value.is_empty() => Ok(Self::Quantity),
            "opaque" if value.is_empty() => Ok(Self::Opaque),
            _ => Err(format!("Invalid native atom specification for {kind:?}.")),
        }
    }

    /// Inspection encoding, not a wire format or public serialisation API.
    pub(crate) fn specification(&self) -> (&'static str, String) {
        match self {
            Self::Symbol(value) => ("symbol", value.clone()),
            Self::OpaqueSymbol => ("opaque_symbol", String::new()),
            Self::Integer(value) => ("integer", value.clone()),
            Self::OpaqueInteger => ("opaque_integer", String::new()),
            Self::AxisIndex(value) => ("axis_index", value.clone()),
            Self::Float(bits) => ("float", format!("{bits:016x}")),
            Self::Operator(op) => ("operator", op.name().to_string()),
            Self::NamedAxis => ("named_axis", String::new()),
            Self::Coordinate => ("coordinate", String::new()),
            Self::Quantity => ("quantity", String::new()),
            Self::Opaque => ("opaque", String::new()),
        }
    }
}

// Python hex(int) produces this canonical spelling, even for integers larger
// than Python's decimal string conversion limit.
fn is_canonical_integer(value: &str) -> bool {
    let (negative, digits) = if let Some(digits) = value.strip_prefix("-0x") {
        (true, digits)
    } else if let Some(digits) = value.strip_prefix("0x") {
        (false, digits)
    } else {
        return false;
    };
    !digits.is_empty()
        && digits
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
        && (!digits.starts_with('0') || (digits == "0" && !negative))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preserve_unbounded_integer_and_float_bits() {
        let large = format!("-0x1{}", "0".repeat(10_000));
        let atom = AtomPayload::from_spec("integer", large.clone()).unwrap();
        assert_eq!(atom, AtomPayload::Integer(large));
        let negative_zero = AtomPayload::from_spec("float", "8000000000000000".into()).unwrap();
        assert_eq!(negative_zero, AtomPayload::Float(1 << 63));
        assert_eq!(
            negative_zero.specification(),
            ("float", "8000000000000000".into())
        );
    }

    #[test]
    fn validate_atom_encodings() {
        for invalid in ["1", "0x", "0x01", "-0x0", "0xABC", "0xg"] {
            assert!(AtomPayload::from_spec("integer", invalid.into()).is_err());
        }
        assert!(AtomPayload::from_spec("float", "0".into()).is_err());
        assert!(AtomPayload::from_spec("operator", "unknown".into()).is_err());
        assert!(AtomPayload::from_spec("opaque", "payload".into()).is_err());
        assert!(AtomPayload::from_spec("other", String::new()).is_err());
    }
}
